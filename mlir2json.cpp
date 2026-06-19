#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstring>
#include <string>
#include <system_error>

namespace json = llvm::json;

namespace mlir2json {

    // A region has a scope that defines stable IDs for values and blocks.
    // Nested regions have their own scope that inherits from the parent region's scope.
    // Value IDs are unique across the whole module so that an operand referencing an
    // enclosing value never collides with a value defined locally in a nested region;
    // block IDs are scoped per region, matching MLIR's region-scoped block labels.
    struct Scope {
        Scope* parent = nullptr;
        llvm::DenseMap<mlir::Value, uint64_t> valueIds;
        llvm::DenseMap<mlir::Block*, uint64_t> blockIds;
        uint64_t nextValueId = 0;  // Only the root scope's counter is used (unique per module).
        uint64_t nextBlockId = 0;  // Unique per region
        uint64_t nextOpId = 0;     // unique per region

        Scope() = default;                                              // For root state
        explicit Scope(Scope* parent) : parent(parent), nextOpId(1) {}  // For nested regions

        // The outermost scope, which owns the shared value-ID counter.
        Scope* root() {
            Scope* s = this;
            while (s->parent)
                s = s->parent;
            return s;
        }

        // Whether this scope or any enclosing scope has assigned `v` an ID.
        bool hasValueId(mlir::Value v) const {
            if (valueIds.contains(v))
                return true;
            if (parent)
                return parent->hasValueId(v);
            return false;
        }

        // Returns the stable, module-unique ID for an SSA value, assigning one on first
        // use. A value is owned by the scope that first defines it; references from nested
        // scopes resolve outward to that owning scope.
        uint64_t getValueId(mlir::Value v) {
            auto it = valueIds.find(v);
            if (it != valueIds.end())
                return it->second;
            if (parent && parent->hasValueId(v))
                return parent->getValueId(v);
            uint64_t id = root()->nextValueId++;
            valueIds[v] = id;
            return id;
        }

        // Returns the stable, region-scoped ID for a block, assigning one on first use.
        uint64_t getBlockId(mlir::Block* b) {
            auto it = blockIds.find(b);
            if (it != blockIds.end())
                return it->second;
            uint64_t id = nextBlockId++;
            blockIds[b] = id;
            return id;
        }
    };

    // Converts printable MLIR object to string.
    template <typename Printable>
    std::string toString(Printable p) {
        std::string s;
        llvm::raw_string_ostream os(s);
        p.print(os);
        return s;
    }

    // Converts a range of items to JSON array, using the provided mapper to convert each item to JSON value.
    template <typename Range, typename Mapper>
    json::Array toJsonArray(Range&& range, Mapper&& mapper) {
        json::Array arr;
        for (auto&& item: range)
            arr.push_back(mapper(item));
        return arr;
    }

    // Overload for ranges of items that are directly convertible to JSON values without a mapper.
    template <typename Range>
    json::Array toJsonArray(Range&& range) {
        json::Array arr;
        for (auto&& item: range)
            arr.push_back(item);
        return arr;
    }

    // Forward declarations
    json::Value serializeType(mlir::Type t, Scope& state);
    json::Value serializeAttr(mlir::Attribute a, Scope& state);
    json::Value serializeOp(mlir::Operation* op, Scope& state);

    // Serializes MLIR type.
    json::Value serializeType(mlir::Type t, Scope& state) {
        json::Object o;
        if (auto x = mlir::dyn_cast<mlir::RankedTensorType>(t)) {
            o["kind"] = "ranked_tensor";
            o["shape"] = toJsonArray(x.getShape());
            o["element"] = serializeType(x.getElementType(), state);
            if (mlir::Attribute enc = x.getEncoding())
                o["encoding"] = serializeAttr(enc, state);
        } else if (auto x = mlir::dyn_cast<mlir::UnrankedTensorType>(t)) {
            o["kind"] = "unranked_tensor";
            o["element"] = serializeType(x.getElementType(), state);
        } else if (auto x = mlir::dyn_cast<mlir::VectorType>(t)) {
            o["kind"] = "vector";
            o["shape"] = toJsonArray(x.getShape());
            o["scalable_dims"] = toJsonArray(x.getScalableDims());
            o["element"] = serializeType(x.getElementType(), state);
        } else if (auto x = mlir::dyn_cast<mlir::MemRefType>(t)) {
            o["kind"] = "memref";
            o["shape"] = toJsonArray(x.getShape());
            o["element"] = serializeType(x.getElementType(), state);
            mlir::Attribute layoutAttr = x.getLayout();
            bool defaultLayout = false;
            if (auto am = mlir::dyn_cast<mlir::AffineMapAttr>(layoutAttr))
                defaultLayout = am.getAffineMap().isIdentity();
            if (!defaultLayout)
                o["layout"] = serializeAttr(layoutAttr, state);
            if (mlir::Attribute ms = x.getMemorySpace())
                o["memory_space"] = serializeAttr(ms, state);
        } else if (auto x = mlir::dyn_cast<mlir::UnrankedMemRefType>(t)) {
            o["kind"] = "unranked_memref";
            o["element"] = serializeType(x.getElementType(), state);
            if (mlir::Attribute ms = x.getMemorySpace())
                o["memory_space"] = serializeAttr(ms, state);
        } else if (auto x = mlir::dyn_cast<mlir::ComplexType>(t)) {
            o["kind"] = "complex";
            o["element"] = serializeType(x.getElementType(), state);
        } else if (auto x = mlir::dyn_cast<mlir::FunctionType>(t)) {
            o["kind"] = "function";
            o["inputs"] = toJsonArray(x.getInputs(),
                                      [&state](mlir::Type i) { return serializeType(i, state); });
            o["results"] = toJsonArray(x.getResults(),
                                       [&state](mlir::Type r) { return serializeType(r, state); });
        } else if (auto x = mlir::dyn_cast<mlir::TupleType>(t)) {
            o["kind"] = "tuple";
            o["elements"] = toJsonArray(x.getTypes(),
                                        [&state](mlir::Type e) { return serializeType(e, state); });
        } else if (auto x = mlir::dyn_cast<mlir::FloatType>(t)) {
            o["kind"] = "float";
            o["width"] = static_cast<int64_t>(x.getWidth());
        } else if (auto x = mlir::dyn_cast<mlir::IntegerType>(t)) {
            o["kind"] = "integer";
            o["width"] = static_cast<int64_t>(x.getWidth());
            o["signed"] = x.isSigned();
        } else if (mlir::isa<mlir::IndexType>(t)) {
            o["kind"] = "index";
        } else if (mlir::isa<mlir::NoneType>(t)) {
            o["kind"] = "none";
        } else {
            o["kind"] = "other";
        }
        o["text"] = toString(t);
        return json::Value(std::move(o));
    }

    // Serializes dense array attribute of a specific type, if possible. Returns true on success.
    template <typename ConcreteAttr, typename ConcreteElem, typename TargetElem = int64_t>
    bool serializeDenseArray(mlir::DenseArrayAttr da, json::Object& data, llvm::StringRef key) {
        if (auto x = mlir::dyn_cast<ConcreteAttr>(da)) {
            json::Array v;
            for (ConcreteElem e: x.asArrayRef()) {
                v.push_back(static_cast<TargetElem>(e));
            }
            data[key] = std::move(v);
            return true;
        }
        return false;
    }

    // Invokes `func` for each element of a dense attribute (once, if it is splat).
    template <typename T, typename Func>
    void collectElements(mlir::DenseElementsAttr de, bool splat, Func&& func) {
        if (splat) {
            func(de.getSplatValue<T>());
        } else {
            for (T val: de.getValues<T>()) {
                func(val);
            }
        }
    }

    // Accumulates named attribute entries, building MLIR attributes on the fly.
    struct EntryBuilder {
        Scope& s;
        mlir::Builder b;
        json::Array entries;
        EntryBuilder(Scope& s, mlir::MLIRContext* ctx) : s(s), b(ctx) {}
        void add(llvm::StringRef name, mlir::Attribute value) {
            json::Object e;
            e["name"] = name.str();
            e["value"] = serializeAttr(value, s);
            entries.push_back(std::move(e));
        }
        void addI64(llvm::StringRef name, int64_t v) { add(name, b.getI64IntegerAttr(v)); }
        void addI64Array(llvm::StringRef name, llvm::ArrayRef<int64_t> v) {
            add(name, b.getDenseI64ArrayAttr(v));
        }
        void addBool(llvm::StringRef name, bool v) { add(name, b.getBoolAttr(v)); }
        void addType(llvm::StringRef name, mlir::Type t) { add(name, mlir::TypeAttr::get(t)); }
    };

    // Serializes MLIR attribute.
    json::Value serializeAttr(mlir::Attribute a, Scope& state) {
        json::Object o;
        if (auto x = mlir::dyn_cast<mlir::IntegerAttr>(a)) {
            if (x.getType().isInteger(1)) {
                o["kind"] = "bool";
                o["value"] = !x.getValue().isZero();
            } else if (x.getValue().getBitWidth() <= 64) {
                o["kind"] = "integer";
                o["value"] = x.getValue().getSExtValue();
            } else {
                o["kind"] = "other";
            }
        } else if (auto x = mlir::dyn_cast<mlir::FloatAttr>(a)) {
            double d = x.getValueAsDouble();
            if (!std::isfinite(d)) {
                o["kind"] = "other";
            } else {
                o["kind"] = "float";
                // `value` is a best-effort numeric convenience: integral values
                // render without a decimal point (e.g. 1 rather than 1.0), and
                // narrower/wider floats are coerced to double. `hex` carries the
                // exact bit pattern and `text` the exact printed form.
                o["value"] = d;
                llvm::SmallString<32> hex;
                x.getValue().bitcastToAPInt().toStringUnsigned(hex, 16);
                o["hex"] = ("0x" + hex).str();
            }
        } else if (auto x = mlir::dyn_cast<mlir::StringAttr>(a)) {
            o["kind"] = "string";
            o["value"] = x.getValue().str();
        } else if (mlir::isa<mlir::UnitAttr>(a)) {
            o["kind"] = "unit";
        } else if (auto x = mlir::dyn_cast<mlir::TypeAttr>(a)) {
            o["kind"] = "type";
            o["type"] = serializeType(x.getValue(), state);
        } else if (auto x = mlir::dyn_cast<mlir::SymbolRefAttr>(a)) {
            o["kind"] = "symbol_ref";
            o["root"] = x.getRootReference().getValue().str();
            o["nested"] = toJsonArray(x.getNestedReferences(),
                                      [](mlir::FlatSymbolRefAttr n) { return n.getValue().str(); });
        } else if (auto x = mlir::dyn_cast<mlir::DenseArrayAttr>(a)) {
            json::Object data;
            mlir::Type elemTy = x.getElementType();
            bool parsed = false;
            if (auto it = mlir::dyn_cast<mlir::IntegerType>(elemTy)) {
                unsigned w = it.getWidth();
                if (w == 1)
                    parsed =
                        serializeDenseArray<mlir::DenseBoolArrayAttr, bool, bool>(x, data, "bool");
                if (w == 8)
                    parsed = serializeDenseArray<mlir::DenseI8ArrayAttr, int8_t>(x, data, "i8");
                if (w == 16)
                    parsed = serializeDenseArray<mlir::DenseI16ArrayAttr, int16_t>(x, data, "i16");
                if (w == 32)
                    parsed = serializeDenseArray<mlir::DenseI32ArrayAttr, int32_t>(x, data, "i32");
                if (w == 64)
                    parsed = serializeDenseArray<mlir::DenseI64ArrayAttr, int64_t>(x, data, "i64");
            } else if (auto ft = mlir::dyn_cast<mlir::FloatType>(elemTy)) {
                unsigned w = ft.getWidth();
                if (w == 32)
                    parsed =
                        serializeDenseArray<mlir::DenseF32ArrayAttr, float, double>(x, data, "f32");
                if (w == 64)
                    parsed = serializeDenseArray<mlir::DenseF64ArrayAttr, double, double>(x, data,
                                                                                          "f64");
            }
            // TODO: add support for other dense array types when needed.
            if (parsed) {
                o["kind"] = "dense_array";
                o["data"] = std::move(data);
            } else {
                o["kind"] = "other";
            }
        } else if (auto x = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
            o["kind"] = "array";
            o["elements"] =
                toJsonArray(x, [&state](mlir::Attribute e) { return serializeAttr(e, state); });
        } else if (auto x = mlir::dyn_cast<mlir::DictionaryAttr>(a)) {
            o["kind"] = "dict";
            o["entries"] = toJsonArray(x, [&state](mlir::NamedAttribute na) {
                json::Object e;
                e["name"] = na.getName().getValue().str();
                e["value"] = serializeAttr(na.getValue(), state);
                return e;
            });
        } else if (auto x = mlir::dyn_cast<mlir::DenseStringElementsAttr>(a)) {
            o["kind"] = "dense_string";
            o["type"] = serializeType(x.getType(), state);
            o["values"] =
                toJsonArray(x.getRawStringData(), [](llvm::StringRef s) { return s.str(); });
        } else if (auto x = mlir::dyn_cast<mlir::DenseResourceElementsAttr>(a)) {
            o["kind"] = "dense_resource";
            o["type"] = serializeType(x.getType(), state);
            o["handle"] = x.getRawHandle().getKey().str();
        } else if (auto x = mlir::dyn_cast<mlir::DenseElementsAttr>(a)) {
            mlir::Type elemTy = x.getElementType();
            bool splat = x.isSplat();
            json::Object data;
            bool success = true;
            if (mlir::isa<mlir::FloatType>(elemTy)) {
                json::Array vals;
                collectElements<llvm::APFloat>(x, splat, [&](llvm::APFloat f) {
                    bool lostInfo = false;
                    f.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven,
                              &lostInfo);
                    double d = f.convertToDouble();
                    if (!std::isfinite(d)) {
                        success = false;
                    }
                    // Best-effort numeric preview; see the FloatAttr note above.
                    // Integral values render without a decimal point (1, not 1.0).
                    vals.push_back(d);
                });
                data["f64"] = std::move(vals);
            } else if (auto it = mlir::dyn_cast<mlir::IntegerType>(elemTy)) {
                json::Array vals;
                if (it.getWidth() == 1) {
                    collectElements<llvm::APInt>(
                        x, splat, [&](llvm::APInt v) { vals.push_back(!v.isZero()); });
                    data["bool"] = std::move(vals);
                } else {
                    collectElements<llvm::APInt>(
                        x, splat, [&](llvm::APInt i) { vals.push_back(i.getSExtValue()); });
                    data["i64"] = std::move(vals);
                }
            } else {
                success = false;
            }
            if (success) {
                o["kind"] = "dense";
                o["splat"] = splat;
                o["type"] = serializeType(x.getType(), state);
                o["data"] = std::move(data);
            } else {
                o["kind"] = "other";
            }
        } else if (auto x = mlir::dyn_cast<mlir::SparseElementsAttr>(a)) {
            o["kind"] = "sparse";
            o["type"] = serializeType(x.getType(), state);
            o["indices"] = serializeAttr(x.getIndices(), state);
            o["values"] = serializeAttr(x.getValues(), state);
        } else if (mlir::isa<mlir::AffineMapAttr>(a)) {
            o["kind"] = "affine_map";
        } else if (mlir::isa<mlir::IntegerSetAttr>(a)) {
            o["kind"] = "integer_set";
        } else if (auto x = mlir::dyn_cast<mlir::StridedLayoutAttr>(a)) {
            o["kind"] = "strided_layout";
            int64_t offset = x.getOffset();
            o["offset"] =
                mlir::ShapedType::isDynamic(offset) ? json::Value(nullptr) : json::Value(offset);
            o["strides"] = toJsonArray(x.getStrides(), [](int64_t s) {
                return mlir::ShapedType::isDynamic(s) ? json::Value(nullptr) : json::Value(s);
            });
        } else if (auto x = mlir::dyn_cast<mlir::DistinctAttr>(a)) {
            o["kind"] = "distinct";
            o["referenced"] = serializeAttr(x.getReferencedAttr(), state);
        } else {
            o["kind"] = "other";
        }
        o["text"] = toString(a);
        return json::Value(std::move(o));
    }

    // Serializes an SSA value definition (an operation result or block argument).
    json::Value serializeValueDef(mlir::Value v, Scope& state) {
        json::Object o;
        o["id"] = static_cast<int64_t>(state.getValueId(v));
        o["type"] = serializeType(v.getType(), state);
        o["location"] = toString(v.getLoc());
        return json::Value(std::move(o));
    }

    // Serializes a block: its ID, arguments, and ordered operations.
    json::Value serializeBlock(mlir::Block& block, Scope& state) {
        json::Object b;
        b["id"] = static_cast<int64_t>(state.getBlockId(&block));
        b["arguments"] = toJsonArray(block.getArguments(), [&state](mlir::BlockArgument arg) {
            return serializeValueDef(arg, state);
        });
        b["operations"] =
            toJsonArray(block, [&state](mlir::Operation& op) { return serializeOp(&op, state); });
        return json::Value(std::move(b));
    }

    // Serializes a region as its ordered list of blocks, under a nested scope.
    json::Value serializeRegion(mlir::Region& region, Scope& state) {
        Scope localState(&state);
        json::Object o;
        o["blocks"] = toJsonArray(region, [&localState](mlir::Block& block) {
            return serializeBlock(block, localState);
        });
        return json::Value(std::move(o));
    }

    // Serializes MLIR operation.
    json::Value serializeOp(mlir::Operation* op, Scope& state) {
        json::Object o;
        o["id"] = static_cast<int64_t>(state.nextOpId++);
        llvm::StringRef name = op->getName().getStringRef();
        o["dialect"] = name.split('.').first.str();
        o["name"] = name.str();

        o["results"] = toJsonArray(op->getResults(),
                                   [&state](mlir::Value r) { return serializeValueDef(r, state); });

        o["operands"] = toJsonArray(op->getOperands(), [&state](mlir::Value opd) {
            return static_cast<int64_t>(state.getValueId(opd));
        });

        json::Array properties;
        if (mlir::Attribute propsAttr = op->getPropertiesAsAttribute()) {
            if (auto pd = mlir::dyn_cast<mlir::DictionaryAttr>(propsAttr)) {
                properties = toJsonArray(pd, [&state](mlir::NamedAttribute na) {
                    json::Object e;
                    e["name"] = na.getName().getValue().str();
                    e["value"] = serializeAttr(na.getValue(), state);
                    return e;
                });
            }
        }
        o["properties"] = std::move(properties);

        o["attributes"] = toJsonArray(op->getDiscardableAttrs(), [&state](mlir::NamedAttribute na) {
            json::Object e;
            e["name"] = na.getName().getValue().str();
            e["value"] = serializeAttr(na.getValue(), state);
            return e;
        });

        o["successors"] = toJsonArray(op->getSuccessors(), [&state](mlir::Block* s) {
            return static_cast<int64_t>(state.getBlockId(s));
        });

        o["regions"] = toJsonArray(op->getRegions(),
                                   [&state](mlir::Region& r) { return serializeRegion(r, state); });

        o["location"] = toString(op->getLoc());
        return json::Value(std::move(o));
    }

    // Converts MLIR file to JSON mirror.
    int toJson(const char* inPath, const char* outPath, mlir::MLIRContext& context) {
        mlir::OwningOpRef<mlir::ModuleOp> module =
            mlir::parseSourceFile<mlir::ModuleOp>(inPath, &context);
        if (!module) {
            llvm::errs() << "error: failed to parse " << inPath << "\n";
            return 1;
        }

        mlir::Operation* root = module->getOperation();
        mlir::Block& body = module->getBodyRegion().front();
        if (!body.empty() && std::next(body.begin()) == body.end() &&
            mlir::isa<mlir::ModuleOp>(body.front()))
            root = &body.front();

        Scope state;
        json::Value rootVal = serializeOp(root, state);

        std::error_code ec;
        llvm::raw_fd_ostream out(outPath, ec);
        if (ec) {
            llvm::errs() << "error: cannot write " << outPath << ": " << ec.message() << "\n";
            return 1;
        }
        out << llvm::formatv("{0:2}", rootVal) << "\n";
        return 0;
    }

}  // namespace mlir2json

namespace json2mlir {

    // Per-region deserialization scope: records the types of values defined in a region
    // and the region ID used to give reconstructed value names a unique prefix.
    struct State {
        const State* parent = nullptr;
        uint64_t regionId = 0;
        uint64_t* nextRegionId = nullptr;
        llvm::DenseMap<uint64_t, std::string> valueTypes;

        State() = default;
        explicit State(const State* parent)
            : parent(parent),
              regionId(parent && parent->nextRegionId ? (*parent->nextRegionId)++ : 0),
              nextRegionId(parent ? parent->nextRegionId : nullptr) {}

        // Returns the printed type text for value `id`, searching enclosing scopes.
        std::string lookupType(uint64_t id) const {
            auto it = valueTypes.find(id);
            if (it != valueTypes.end())
                return it->second;
            if (parent)
                return parent->lookupType(id);
            return "none";
        }

        // Returns the region ID of the scope that defines value `id`.
        uint64_t getValueRegionId(uint64_t id) const {
            if (valueTypes.contains(id))
                return regionId;
            if (parent)
                return parent->getValueRegionId(id);
            return 0;
        }
    };

    // Builds the reconstructed SSA name for a value, unique across regions.
    inline std::string formatValueName(uint64_t id, const State& state) {
        uint64_t rId = state.getValueRegionId(id);
        return "v_" + std::to_string(rId) + "_" + std::to_string(id);
    }

    // Extracts an integer field from a JSON object.
    uint64_t intField(const json::Object& o, llvm::StringRef key) {
        return static_cast<uint64_t>(o.getInteger(key).value_or(0));
    }

    // Converts a JSON value to a 64-bit integer ID.
    uint64_t asId(const json::Value& v) {
        return static_cast<uint64_t>(v.getAsInteger().value_or(0));
    }

    // Retrieves type text representation from JSON object.
    std::string typeText(const json::Object* typeObj) {
        if (!typeObj)
            return "none";
        return typeObj->getString("text").value_or("none").str();
    }

    // Records the types of all values defined directly in a region (block arguments
    // and operation results) into the region's scope.
    void populateRegionTypes(const json::Object& region, State& state) {
        if (const json::Array* blocks = region.getArray("blocks")) {
            for (const json::Value& bv: *blocks) {
                if (const json::Object* b = bv.getAsObject()) {
                    if (const json::Array* args = b->getArray("arguments")) {
                        for (const json::Value& av: *args) {
                            if (const json::Object* ao = av.getAsObject()) {
                                state.valueTypes[intField(*ao, "id")] =
                                    typeText(ao->getObject("type"));
                            }
                        }
                    }
                    if (const json::Array* ops = b->getArray("operations")) {
                        for (const json::Value& ov: *ops) {
                            if (const json::Object* o = ov.getAsObject()) {
                                if (const json::Array* results = o->getArray("results")) {
                                    for (const json::Value& rv: *results) {
                                        if (const json::Object* ro = rv.getAsObject()) {
                                            state.valueTypes[intField(*ro, "id")] =
                                                typeText(ro->getObject("type"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Applies `func` to each array element, separating outputs with ", ".
    template <typename Func>
    void emitCommaSeparated(const json::Array* arr, llvm::raw_ostream& os, Func&& func) {
        if (!arr || arr->empty())
            return;
        for (size_t i = 0; i < arr->size(); ++i) {
            if (i)
                os << ", ";
            func((*arr)[i], os);
        }
    }

    // Formats properties or attributes to a string.
    std::string formatNamedAttrs(const json::Array& arr) {
        std::string s;
        llvm::raw_string_ostream os(s);
        bool first = true;
        for (const json::Value& av: arr) {
            if (const json::Object* a = av.getAsObject()) {
                if (!first)
                    os << ", ";
                first = false;
                os << a->getString("name").value_or("") << " = ";
                if (const json::Object* v = a->getObject("value"))
                    os << v->getString("text").value_or("");
            }
        }
        return s;
    }

    // Forward declarations
    void emitOp(const json::Object& op, llvm::raw_ostream& os, const State& state);

    // Emits a block label and, if present, its parenthesized typed arguments.
    void emitBlockHeader(const json::Object& b, llvm::raw_ostream& os, const State& state) {
        os << "^bb" << intField(b, "id");
        const json::Array* args = b.getArray("arguments");
        if (!args || args->empty()) {
            os << ":\n";
            return;
        }
        os << "(";
        emitCommaSeparated(args, os, [&state](const json::Value& val, llvm::raw_ostream& out) {
            const json::Object* a = val.getAsObject();
            out << "%" << formatValueName(intField(*a, "id"), state) << ": "
                << typeText(a->getObject("type"));
            if (auto loc = a->getString("location"))
                if (!loc->empty())
                    out << " " << *loc;
        });
        os << "):\n";
    }

    // Emits a block: its header followed by each of its operations.
    void emitBlock(const json::Object& b, llvm::raw_ostream& os, const State& state) {
        emitBlockHeader(b, os, state);
        if (const json::Array* ops = b.getArray("operations"))
            for (const json::Value& o: *ops)
                if (const json::Object* oo = o.getAsObject())
                    emitOp(*oo, os, state);
    }

    // Emits a region as a brace-enclosed list of blocks, under a nested scope.
    void emitRegion(const json::Object& region, llvm::raw_ostream& os, const State& parentState) {
        State localState(&parentState);
        populateRegionTypes(region, localState);
        os << "{\n";
        if (const json::Array* blocks = region.getArray("blocks"))
            for (const json::Value& bv: *blocks)
                if (const json::Object* b = bv.getAsObject())
                    emitBlock(*b, os, localState);
        os << "}";
    }

    // Emits generic form of an operation to standard raw_ostream.
    void emitOp(const json::Object& op, llvm::raw_ostream& os, const State& state) {
        const json::Array* results = op.getArray("results");
        const json::Array* operands = op.getArray("operands");

        if (results && !results->empty()) {
            emitCommaSeparated(
                results, os, [&state](const json::Value& val, llvm::raw_ostream& out) {
                    out << "%" << formatValueName(intField(*val.getAsObject(), "id"), state);
                });
            os << " = ";
        }
        os << '"' << op.getString("name").value_or("") << "\"";
        os << "(";
        if (operands) {
            emitCommaSeparated(operands, os,
                               [&state](const json::Value& val, llvm::raw_ostream& out) {
                                   out << "%" << formatValueName(asId(val), state);
                               });
        }
        os << ")";
        if (const json::Array* successors = op.getArray("successors")) {
            if (!successors->empty()) {
                os << " [";
                emitCommaSeparated(successors, os,
                                   [](const json::Value& val, llvm::raw_ostream& out) {
                                       out << "^bb" << asId(val);
                                   });
                os << "]";
            }
        }
        if (const json::Array* properties = op.getArray("properties")) {
            if (!properties->empty()) {
                std::string body = formatNamedAttrs(*properties);
                if (!body.empty())
                    os << " <{" << body << "}>";
            }
        }
        if (const json::Array* regions = op.getArray("regions")) {
            if (!regions->empty()) {
                os << " (";
                emitCommaSeparated(regions, os,
                                   [&state](const json::Value& val, llvm::raw_ostream& out) {
                                       emitRegion(*val.getAsObject(), out, state);
                                   });
                os << ")";
            }
        }
        if (const json::Array* attrs = op.getArray("attributes")) {
            if (!attrs->empty()) {
                std::string body = formatNamedAttrs(*attrs);
                if (!body.empty())
                    os << " {" << body << "}";
            }
        }
        os << " : (";
        if (operands) {
            emitCommaSeparated(operands, os,
                               [&state](const json::Value& val, llvm::raw_ostream& out) {
                                   out << state.lookupType(asId(val));
                               });
        }
        os << ") -> (";
        if (results) {
            emitCommaSeparated(results, os, [](const json::Value& val, llvm::raw_ostream& out) {
                out << typeText(val.getAsObject()->getObject("type"));
            });
        }
        os << ")";
        if (auto loc = op.getString("location"))
            if (!loc->empty())
                os << " " << *loc;
        os << "\n";
    }

    // Converts JSON mirror to MLIR file.
    int fromJson(const char* inPath, const char* outPath, mlir::MLIRContext& context) {
        auto bufOr = llvm::MemoryBuffer::getFile(inPath);
        if (!bufOr) {
            llvm::errs() << "error: cannot read " << inPath << ": " << bufOr.getError().message()
                         << "\n";
            return 1;
        }

        auto parsed = llvm::json::parse((*bufOr)->getBuffer());
        if (!parsed) {
            llvm::errs() << "error: invalid JSON: " << llvm::toString(parsed.takeError()) << "\n";
            return 1;
        }
        const json::Object* root = parsed->getAsObject();
        if (!root) {
            llvm::errs() << "error: JSON is not an object\n";
            return 1;
        }

        uint64_t nextRegionId = 0;
        State state;
        state.nextRegionId = &nextRegionId;
        state.regionId = nextRegionId++;
        if (const json::Array* results = root->getArray("results")) {
            for (const json::Value& rv: *results) {
                if (const json::Object* ro = rv.getAsObject()) {
                    state.valueTypes[intField(*ro, "id")] = typeText(ro->getObject("type"));
                }
            }
        }
        std::string outStr;
        llvm::raw_string_ostream os(outStr);
        emitOp(*root, os, state);

        mlir::OwningOpRef<mlir::ModuleOp> module =
            mlir::parseSourceString<mlir::ModuleOp>(outStr, &context);
        if (!module) {
            llvm::errs() << "error: failed to parse reconstructed IR. Reconstruction was:\n"
                         << outStr << "\n";
            return 1;
        }
        if (mlir::failed(mlir::verify(*module))) {
            llvm::errs() << "error: reconstructed IR failed verification\n";
            return 1;
        }

        mlir::Operation* toPrint = module->getOperation();
        mlir::Block& body = module->getBodyRegion().front();
        if (!body.empty() && std::next(body.begin()) == body.end() &&
            mlir::isa<mlir::ModuleOp>(body.front()))
            toPrint = &body.front();

        std::error_code ec;
        llvm::raw_fd_ostream out(outPath, ec);
        if (ec) {
            llvm::errs() << "error: cannot write " << outPath << ": " << ec.message() << "\n";
            return 1;
        }
        toPrint->print(out, mlir::OpPrintingFlags().enableDebugInfo());
        return 0;
    }

}  // namespace json2mlir

// Prints command-line usage and returns a failure exit code.
static int usage(const char* prog) {
    llvm::errs() << "usage: " << prog << " <to-json|from-json> <input> -o <output>\n";
    return 1;
}

// Entry point: dispatches to the to-json or from-json conversion by mode.
int main(int argc, char** argv) {
    if (argc != 5 || std::strcmp(argv[3], "-o") != 0) {
        return usage(argv[0]);
    }

    mlir::DialectRegistry registry;
    mlir::registerAllDialects(registry);

    mlir::MLIRContext context(registry);
    context.allowUnregisteredDialects(true);

    llvm::StringRef mode(argv[1]);
    if (mode == "to-json" || mode == "tojson") {
        return mlir2json::toJson(argv[2], argv[4], context);
    }
    if (mode == "from-json" || mode == "fromjson") {
        return json2mlir::fromJson(argv[2], argv[4], context);
    }
    return usage(argv[0]);
}
