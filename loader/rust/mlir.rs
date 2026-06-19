//! Generic, dialect-agnostic mirror of MLIR IR for JSON round-tripping.
use std::fmt::{self, Display, Formatter, Write};
use std::fs;
use std::path::Path;

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};
/// An MLIR Operation id
pub type OpId = u32;
/// An MLIR SSA value id.
pub type ValueId = u32;
/// An MLIR block id.
pub type BlockId = u32;
/// An MLIR type.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Type {
    Integer {
        width: u32,
        #[serde(default)]
        signed: bool,
        text: String,
    },
    Index {
        text: String,
    },
    Float {
        width: u32,
        text: String,
    },
    Complex {
        element: Box<Type>,
        text: String,
    },
    Function {
        #[serde(default)]
        inputs: Vec<Type>,
        #[serde(default)]
        results: Vec<Type>,
        text: String,
    },
    Tuple {
        #[serde(default)]
        elements: Vec<Type>,
        text: String,
    },
    Vector {
        #[serde(default)]
        shape: Vec<i64>,
        #[serde(default)]
        scalable_dims: Vec<bool>,
        element: Box<Type>,
        text: String,
    },
    #[serde(rename = "ranked_tensor")]
    Tensor {
        #[serde(default)]
        shape: Vec<i64>,
        element: Box<Type>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encoding: Option<Box<Attribute>>,
        text: String,
    },
    UnrankedTensor {
        element: Box<Type>,
        text: String,
    },
    #[serde(rename = "memref")]
    MemRef {
        #[serde(default)]
        shape: Vec<i64>,
        element: Box<Type>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        layout: Option<Box<Attribute>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_space: Option<Box<Attribute>>,
        text: String,
    },
    #[serde(rename = "unranked_memref")]
    UnrankedMemRef {
        element: Box<Type>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_space: Option<Box<Attribute>>,
        text: String,
    },
    #[serde(rename = "none")]
    None_ {
        text: String,
    },
    Other {
        text: String,
    },
}
impl Type {
    /// The exact printed form of this type.
    pub fn text(&self) -> &str {
        match self {
            Type::Integer { text, .. }
            | Type::Index { text }
            | Type::Float { text, .. }
            | Type::Complex { text, .. }
            | Type::Function { text, .. }
            | Type::Tuple { text, .. }
            | Type::Vector { text, .. }
            | Type::Tensor { text, .. }
            | Type::UnrankedTensor { text, .. }
            | Type::MemRef { text, .. }
            | Type::UnrankedMemRef { text, .. }
            | Type::None_ { text }
            | Type::Other { text } => text,
        }
    }
}
/// The numeric payload of a dense elements attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseData {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}
impl DenseData {
    /// The number of elements in the payload.
    pub fn len(&self) -> usize {
        match self {
            DenseData::Bool(v) => v.len(),
            DenseData::I64(v) => v.len(),
            DenseData::F64(v) => v.len(),
        }
    }
    /// Whether the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The bool payload, panicking if this isn't bool data.
    pub fn as_bool(&self) -> &Vec<bool> {
        match self {
            DenseData::Bool(v) => v,
            _ => panic!("not a bool dense data"),
        }
    }
    /// The i64 payload, panicking if this isn't i64 data.
    pub fn as_i64(&self) -> &Vec<i64> {
        match self {
            DenseData::I64(v) => v,
            _ => panic!("not an i64 dense data"),
        }
    }
    /// The f64 payload, panicking if this isn't f64 data.
    pub fn as_f64(&self) -> &Vec<f64> {
        match self {
            DenseData::F64(v) => v,
            _ => panic!("not an f64 dense data"),
        }
    }
}
/// The numeric payload of a dense array attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseArrayData {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}
impl DenseArrayData {
    /// The number of elements in the payload.
    pub fn len(&self) -> usize {
        match self {
            DenseArrayData::Bool(v) => v.len(),
            DenseArrayData::I8(v) => v.len(),
            DenseArrayData::I16(v) => v.len(),
            DenseArrayData::I32(v) => v.len(),
            DenseArrayData::I64(v) => v.len(),
            DenseArrayData::F32(v) => v.len(),
            DenseArrayData::F64(v) => v.len(),
        }
    }
    /// Whether the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The bool payload, panicking if this isn't bool data.
    pub fn as_bool(&self) -> &Vec<bool> {
        match self {
            DenseArrayData::Bool(v) => v,
            _ => panic!("not a bool dense array data"),
        }
    }
    /// The i8 payload, panicking if this isn't i8 data.
    pub fn as_i8(&self) -> &Vec<i8> {
        match self {
            DenseArrayData::I8(v) => v,
            _ => panic!("not an i8 dense array data"),
        }
    }
    /// The i16 payload, panicking if this isn't i16 data.
    pub fn as_i16(&self) -> &Vec<i16> {
        match self {
            DenseArrayData::I16(v) => v,
            _ => panic!("not an i16 dense array data"),
        }
    }
    /// The i32 payload, panicking if this isn't i32 data.
    pub fn as_i32(&self) -> &Vec<i32> {
        match self {
            DenseArrayData::I32(v) => v,
            _ => panic!("not an i32 dense array data"),
        }
    }
    /// The i64 payload, panicking if this isn't i64 data.
    pub fn as_i64(&self) -> &Vec<i64> {
        match self {
            DenseArrayData::I64(v) => v,
            _ => panic!("not an i64 dense array data"),
        }
    }
    /// The f32 payload, panicking if this isn't f32 data.
    pub fn as_f32(&self) -> &Vec<f32> {
        match self {
            DenseArrayData::F32(v) => v,
            _ => panic!("not an f32 dense array data"),
        }
    }
    /// The f64 payload, panicking if this isn't f64 data.
    pub fn as_f64(&self) -> &Vec<f64> {
        match self {
            DenseArrayData::F64(v) => v,
            _ => panic!("not an f64 dense array data"),
        }
    }
}
/// An MLIR attribute.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Attribute {
    Integer {
        value: i64,
        text: String,
    },
    Float {
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hex: Option<String>,
        text: String,
    },
    Bool {
        value: bool,
        text: String,
    },
    String {
        value: String,
        text: String,
    },
    Type {
        #[serde(rename = "type")]
        ty: Type,
        text: String,
    },
    Unit {
        text: String,
    },
    SymbolRef {
        root: String,
        #[serde(default)]
        nested: Vec<String>,
        text: String,
    },
    DenseArray {
        data: DenseArrayData,
        text: String,
    },
    Array {
        #[serde(default)]
        elements: Vec<Attribute>,
        text: String,
    },
    Dict {
        #[serde(default)]
        entries: Vec<NamedAttribute>,
        text: String,
    },
    Dense {
        #[serde(rename = "type")]
        ty: Type,
        splat: bool,
        data: DenseData,
        text: String,
    },
    DenseString {
        #[serde(rename = "type")]
        ty: Type,
        values: Vec<String>,
        text: String,
    },
    DenseResource {
        #[serde(rename = "type")]
        ty: Type,
        handle: String,
        text: String,
    },
    Sparse {
        #[serde(rename = "type")]
        ty: Type,
        indices: Box<Attribute>,
        values: Box<Attribute>,
        text: String,
    },
    AffineMap {
        text: String,
    },
    IntegerSet {
        text: String,
    },
    StridedLayout {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        offset: Option<i64>,
        #[serde(default)]
        strides: Vec<Option<i64>>,
        text: String,
    },
    Distinct {
        referenced: Box<Attribute>,
        text: String,
    },
    Other {
        text: String,
    },
}
impl Attribute {
    /// The exact printed form of this attribute.
    pub fn text(&self) -> &str {
        match self {
            Attribute::Integer { text, .. }
            | Attribute::Float { text, .. }
            | Attribute::Bool { text, .. }
            | Attribute::String { text, .. }
            | Attribute::Type { text, .. }
            | Attribute::Unit { text }
            | Attribute::SymbolRef { text, .. }
            | Attribute::DenseArray { text, .. }
            | Attribute::Array { text, .. }
            | Attribute::Dict { text, .. }
            | Attribute::Dense { text, .. }
            | Attribute::DenseString { text, .. }
            | Attribute::DenseResource { text, .. }
            | Attribute::Sparse { text, .. }
            | Attribute::AffineMap { text }
            | Attribute::IntegerSet { text }
            | Attribute::StridedLayout { text, .. }
            | Attribute::Distinct { text, .. }
            | Attribute::Other { text } => text,
        }
    }
    /// The integer value, panicking if this isn't an integer attribute.
    pub fn as_integer(&self) -> i64 {
        match self {
            Attribute::Integer { value, .. } => *value,
            _ => panic!("not an integer attribute"),
        }
    }
    /// The dense-array payload, panicking if this isn't a dense array attribute.
    pub fn as_dense_array(&self) -> &DenseArrayData {
        match self {
            Attribute::DenseArray { data, .. } => data,
            _ => panic!("not a dense array attribute"),
        }
    }
    /// The values as an i64 vector, expanding splats and widening narrower ints.
    pub fn as_i64_vec(&self) -> Vec<i64> {
        match self {
            Attribute::DenseArray { data, .. } => match data {
                DenseArrayData::I64(v) => v.clone(),
                DenseArrayData::I32(v) => v.iter().map(|&x| x as i64).collect(),
                DenseArrayData::I16(v) => v.iter().map(|&x| x as i64).collect(),
                DenseArrayData::I8(v) => v.iter().map(|&x| x as i64).collect(),
                _ => panic!("unsupported dense array data for i64 vec: {:?}", data),
            },
            Attribute::Dense {
                data, splat, ty, ..
            } => match data {
                DenseData::I64(v) => {
                    if *splat {
                        let size = match ty {
                            Type::Tensor { shape, .. } => shape.iter().product::<i64>() as usize,
                            _ => 1,
                        };
                        vec![v.first().copied().unwrap_or(0); size]
                    } else {
                        v.clone()
                    }
                }
                _ => panic!("unsupported dense data for i64 vec: {:?}", data),
            },
            _ => panic!("not a dense i64 array/dense attribute: {:?}", self),
        }
    }
    /// The values as a bool vector, expanding splats.
    pub fn as_bool_vec(&self) -> Vec<bool> {
        match self {
            Attribute::DenseArray { data, .. } => match data {
                DenseArrayData::Bool(v) => v.clone(),
                _ => panic!("unsupported dense array data for bool vec"),
            },
            Attribute::Dense {
                data, splat, ty, ..
            } => match data {
                DenseData::Bool(v) => {
                    if *splat {
                        let size = match ty {
                            Type::Tensor { shape, .. } => shape.iter().product::<i64>() as usize,
                            _ => 1,
                        };
                        vec![v.first().copied().unwrap_or(false); size]
                    } else {
                        v.clone()
                    }
                }
                _ => panic!("unsupported dense data for bool vec"),
            },
            _ => panic!("not a dense bool array/dense attribute"),
        }
    }
    /// The (type, splat flag, data) of a dense attribute, panicking otherwise.
    pub fn as_dense(&self) -> (&Type, bool, &DenseData) {
        match self {
            Attribute::Dense {
                ty, splat, data, ..
            } => (ty, *splat, data),
            _ => panic!("not a dense attribute"),
        }
    }
    /// The (root, nested) references of a symbol-ref attribute, panicking otherwise.
    pub fn as_symbol_ref(&self) -> (&str, &[String]) {
        match self {
            Attribute::SymbolRef { root, nested, .. } => (root, nested),
            _ => panic!("not a symbol reference attribute"),
        }
    }
    /// The (offset, strides) of a strided-layout attribute, panicking otherwise.
    pub fn as_strided_layout(&self) -> (Option<i64>, &[Option<i64>]) {
        match self {
            Attribute::StridedLayout {
                offset, strides, ..
            } => (*offset, strides),
            _ => panic!("not a strided layout attribute"),
        }
    }
    /// The entries of a dict attribute, panicking if this isn't a dict.
    pub fn as_dict(&self) -> &[NamedAttribute] {
        match self {
            Attribute::Dict { entries, .. } => entries,
            _ => panic!("not a dict attribute"),
        }
    }
    /// The value of a named entry in a dict attribute, panicking if absent.
    pub fn dict_entry(&self, name: &str) -> &Attribute {
        self.as_dict()
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("dict attribute has no entry named `{}`.", name))
            .value()
    }
    /// The elements of an array attribute, treated as a tuple; panics otherwise.
    pub fn as_tuple(&self) -> &[Attribute] {
        match self {
            Attribute::Array { elements, .. } => elements,
            _ => panic!("not a tuple attribute"),
        }
    }
    /// The wrapped type of a type attribute, panicking otherwise.
    pub fn as_type(&self) -> &Type {
        match self {
            Attribute::Type { ty, .. } => ty,
            _ => panic!("not a type attribute"),
        }
    }
    /// The string value, panicking if this isn't a string attribute.
    pub fn as_string(&self) -> &str {
        match self {
            Attribute::String { value, .. } => value,
            _ => panic!("not a string attribute"),
        }
    }
    /// The bool value, panicking if this isn't a bool attribute.
    pub fn as_bool(&self) -> bool {
        match self {
            Attribute::Bool { value, .. } => *value,
            _ => panic!("not a bool attribute"),
        }
    }
    /// The float value, panicking if this isn't a float attribute.
    pub fn as_float(&self) -> f64 {
        match self {
            Attribute::Float { value, .. } => *value,
            _ => panic!("not a float attribute"),
        }
    }
    /// The elements of an array attribute, panicking otherwise.
    pub fn as_array(&self) -> &[Attribute] {
        match self {
            Attribute::Array { elements, .. } => elements,
            _ => panic!("not an array attribute"),
        }
    }
    /// Builds a `array<i64: ...>` dense-array attribute from values.
    pub fn dense_i64_array(values: &[i64]) -> Self {
        let text = if values.is_empty() {
            "array<i64>".to_string()
        } else {
            let body = values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
            format!("array<i64: {body}>")
        };
        Attribute::DenseArray {
            data: DenseArrayData::I64(values.to_vec()),
            text,
        }
    }
    /// Builds a `array<i1: ...>` dense-array attribute from values.
    pub fn dense_bool_array(values: &[bool]) -> Self {
        let text = if values.is_empty() {
            "array<i1>".to_string()
        } else {
            let body = values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
            format!("array<i1: {body}>")
        };
        Attribute::DenseArray {
            data: DenseArrayData::Bool(values.to_vec()),
            text,
        }
    }
    /// Builds an integer attribute.
    pub fn integer(value: i64) -> Self {
        Attribute::Integer {
            value,
            text: value.to_string(),
        }
    }
    /// Builds a bool attribute.
    pub fn bool(value: bool) -> Self {
        Attribute::Bool {
            value,
            text: value.to_string(),
        }
    }
    /// Builds a string attribute (text is the quoted/escaped form).
    pub fn string(value: &str) -> Self {
        Attribute::String {
            value: value.to_string(),
            text: format!("{:?}", value),
        }
    }
    /// Builds a type attribute.
    pub fn type_(ty: Type) -> Self {
        let text = ty.text().to_string();
        Attribute::Type { ty, text }
    }
    /// Builds a dict attribute, rendering its `{name = value, ...}` text.
    pub fn dict(entries: Vec<NamedAttribute>) -> Self {
        let text = format!(
            "{{{}}}",
            entries
                .iter()
                .map(|e| format!("{} = {}", e.name, e.value.text()))
                .collect::<Vec<_>>()
                .join(", ")
        );
        Attribute::Dict { entries, text }
    }
    /// Builds an array attribute, rendering its `[a, b, ...]` text.
    pub fn array(elements: Vec<Attribute>) -> Self {
        let text = format!(
            "[{}]",
            elements.iter().map(|e| e.text()).collect::<Vec<_>>().join(", ")
        );
        Attribute::Array { elements, text }
    }
}
/// A `name = attribute` pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedAttribute {
    pub name: String,
    pub value: Attribute,
}
impl NamedAttribute {
    /// Builds a `name = value` pair.
    pub fn new(name: &str, value: Attribute) -> Self {
        NamedAttribute {
            name: name.to_string(),
            value,
        }
    }
    /// The entry's name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// The entry's attribute value.
    pub fn value(&self) -> &Attribute {
        &self.value
    }
    /// The exact printed form of the entry's value.
    pub fn text(&self) -> &str {
        self.value.text()
    }
}
/// An SSA value definition — an operation result or a block argument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Value {
    /// Unique id for a value within a region.
    pub id: ValueId,
    /// The type of this value, e.g. `i32` or `tensor<4xf32>`.
    #[serde(rename = "type")]
    pub ty: Type,
    /// Printed location, e.g. `loc("x")`.
    #[serde(default)]
    pub location: String,
}
/// A block: contains an id, arguments, and ordered operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    /// Unique id within the region.
    pub id: BlockId,
    /// Block arguments.
    #[serde(default)]
    pub arguments: Vec<Value>,
    /// Operations in this block, in order.
    #[serde(default)]
    pub operations: Vec<Operation>,
}
/// A region: an ordered list of blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    /// Blocks in this region, in order.
    #[serde(default)]
    pub blocks: Vec<Block>,
}
/// A generic MLIR operation. Modules and functions are operations too.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operation {
    /// Unique id for this operation within a region.
    pub id: OpId,
    /// Dialect prefix, e.g. `scf` for `scf.for`.
    pub dialect: String,
    /// Fully-qualified op name, e.g. `scf.for`.
    pub name: String,
    /// Operand value IDs.
    #[serde(default)]
    pub operands: Vec<ValueId>,
    #[serde(default)]
    pub results: Vec<Value>,
    /// Inherent attributes (properties).
    #[serde(default)]
    pub properties: Vec<NamedAttribute>,
    /// Discardable attributes.
    #[serde(default)]
    pub attributes: Vec<NamedAttribute>,
    /// Successor block IDs.
    #[serde(default)]
    pub successors: Vec<BlockId>,
    #[serde(default)]
    pub regions: Vec<Region>,
    /// Printed location, e.g. `loc("x")`.
    #[serde(default)]
    pub location: String,
}
/// Resolves the path to the `mlir2json` binary, trying in order: the
/// `MLIR2JSON_BIN` environment variable, the build output relative to this
/// crate (standalone checkout), then the original vendored path used when this
/// loader is embedded under `tools/mlir2json` in a parent project.
pub fn mlir2json_binary() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("MLIR2JSON_BIN") {
        return std::path::PathBuf::from(p);
    }
    let standalone = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/mlir2json");
    if standalone.exists() {
        return standalone;
    }
    std::path::PathBuf::from("tools/mlir2json/build/mlir2json")
}
impl Operation {
    /// Look up an attribute by name, panicking if not found.
    pub fn attr(&self, name: &str) -> &Attribute {
        self.try_attr(name).unwrap_or_else(|| {
            panic!(
                "operation `{}` has no attribute named `{}`.",
                self.name, name
            )
        })
    }
    /// Look up an attribute by name, returning None if not found.
    pub fn try_attr(&self, name: &str) -> Option<&Attribute> {
        self.properties
            .iter()
            .chain(self.attributes.iter())
            .find(|a| a.name == name)
            .map(|a| &a.value)
    }
    /// Visit this operation and every nested operation, depth-first.
    pub fn walk<'a, F: FnMut(&'a Operation)>(&'a self, mut f: F) {
        fn walk_inner<'a>(op: &'a Operation, f: &mut dyn FnMut(&'a Operation)) {
            f(op);
            for region in &op.regions {
                for block in &region.blocks {
                    for next_op in &block.operations {
                        walk_inner(next_op, f);
                    }
                }
            }
        }
        walk_inner(self, &mut f);
    }
    /// Look up the operand at `idx`, panicking if it's out of bounds.
    pub fn operand(&self, idx: usize) -> &ValueId {
        self.operands.get(idx).unwrap_or_else(|| {
            panic!(
                "operation `{}` has no operand at index {} (only {} operands).",
                self.name,
                idx,
                self.operands.len()
            )
        })
    }
    /// Look up the result at `idx`, panicking if it's out of bounds.
    pub fn result(&self, idx: usize) -> &Value {
        self.results.get(idx).unwrap_or_else(|| {
            panic!(
                "operation `{}` has no result at index {} (only {} results).",
                self.name,
                idx,
                self.results.len()
            )
        })
    }
    /// Look up the region at `idx`, panicking if out of bounds.
    pub fn region(&self, idx: usize) -> &Region {
        self.regions.get(idx).unwrap_or_else(|| {
            panic!(
                "operation `{}` has no region at index {} (only {} regions).",
                self.name,
                idx,
                self.regions.len()
            )
        })
    }
    /// The names of this op's properties, in source order.
    pub fn property_names(&self) -> Vec<String> {
        self.properties.iter().map(|p| p.name.clone()).collect()
    }
    /// The names of this op's discardable attributes, in source order.
    pub fn attribute_names(&self) -> Vec<String> {
        self.attributes.iter().map(|a| a.name.clone()).collect()
    }
    /// Look up a property by name, panicking if it's not found.
    pub fn property(&self, name: &str) -> &Attribute {
        self.properties
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| {
                panic!(
                    "operation `{}` has no property named `{}` (properties are {}).",
                    self.name,
                    name,
                    self.property_names().join(", ")
                )
            })
            .value()
    }
    /// Look up an attribute by name, panicking if it's not found.
    pub fn attribute(&self, name: &str) -> &Attribute {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .unwrap_or_else(|| {
                panic!(
                    "operation `{}` has no attribute named `{}` (attributes are {}).",
                    self.name,
                    name,
                    self.attribute_names().join(", ")
                )
            })
            .value()
    }
    /// The types of this op's results, in order.
    pub fn result_types(&self) -> Vec<&Type> {
        self.results.iter().map(|r| &r.ty).collect()
    }
    /// First operation in first region in first block, or `None` if there are no regions/blocks/ops.
    pub fn first_operation(&self) -> Option<&Operation> {
        self.regions
            .first()
            .and_then(|r| r.blocks.first())
            .and_then(|b| b.operations.first())
    }
    /// First block of the first region, or `None` if there are none.
    pub fn first_block(&self) -> Option<&Block> {
        self.regions.first().and_then(|r| r.blocks.first())
    }

    /// Load an operation from a JSON file produced by `mlir2json to-json`.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Operation> {
        let path = path.as_ref();
        let contents =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json_str(&contents)
            .with_context(|| format!("parsing MLIR JSON from {}", path.display()))
    }
    /// Parse an operation from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Operation> {
        Ok(serde_json::from_str(json)?)
    }
    /// Load an operation from an MLIR file using `mlir2json`.
    pub fn from_mlir_file<P: AsRef<Path>>(path: P) -> Result<Operation> {
        let path = path.as_ref();
        let counter = {
            static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
        let tmp_json = std::env::temp_dir().join(format!(
            "mlir_to_json_{}_{}.json",
            std::process::id(),
            counter
        ));
        let status = std::process::Command::new(mlir2json_binary())
            .arg("to-json")
            .arg(path)
            .arg("-o")
            .arg(&tmp_json)
            .status()
            .with_context(|| "failed to execute mlir2json")?;
        if !status.success() {
            anyhow::bail!("mlir2json to-json failed for file {}", path.display());
        }
        let op = Self::from_json_file(&tmp_json);
        let _ = fs::remove_file(tmp_json);
        op
    }
    /// Parse an operation from an MLIR string using `mlir2json`.
    pub fn from_mlir_str(mlir: &str) -> Result<Operation> {
        let counter = {
            static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
        let tmp_mlir =
            std::env::temp_dir().join(format!("mlir_str_{}_{}.mlir", std::process::id(), counter));
        fs::write(&tmp_mlir, mlir)
            .with_context(|| format!("writing temporary MLIR file {}", tmp_mlir.display()))?;
        let op = Self::from_mlir_file(&tmp_mlir);
        let _ = fs::remove_file(tmp_mlir);
        op
    }
    /// Serialize the mirror to a compact JSON string.
    pub fn to_json_str(&self) -> Result<String> {
        let val = serde_json::to_value(self)?;
        Ok(serde_json::to_string(&val)?)
    }
    /// Write the mirror back to JSON, ready for `mlir2json from-json`.
    pub fn to_json_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        let val = serde_json::to_value(self)?;
        let json = serde_json::to_string_pretty(&val)?;
        fs::write(path, json).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }
    /// Every operation in the tree, depth-first (this op included).
    pub fn walk_ops(&self) -> Vec<&Operation> {
        let mut ops = Vec::new();
        self.walk(|op| ops.push(op));
        ops
    }
}
// Pretty-printer for the MLIR mirror to render a less verbose textual form.
const INDENT: &str = "  ";
/// Elements limit for dense preview.
const DENSE_PREVIEW: usize = 8;
/// Writes `level` units of indentation.
fn indent(f: &mut dyn Write, level: usize) -> fmt::Result {
    for _ in 0..level {
        f.write_str(INDENT)?;
    }
    Ok(())
}
/// Writes a shape dimension, rendering the dynamic sentinel as `?`.
fn write_dim(f: &mut dyn Write, dim: i64) -> fmt::Result {
    if dim == i64::MIN {
        f.write_char('?')
    } else {
        write!(f, "{dim}")
    }
}
/// Renders a compact, less-verbose form of the type.
impl Display for Type {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Type::Integer { text, .. } | Type::Index { text } | Type::Float { text, .. } => {
                f.write_str(text)
            }
            Type::Complex { element, .. } => write!(f, "cplx<{element}>"),
            Type::Function {
                inputs, results, ..
            } => {
                f.write_char('(')?;
                for (i, t) in inputs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{t}")?;
                }
                f.write_str(") → ")?;
                if results.len() == 1 {
                    write!(f, "{}", results[0])
                } else {
                    f.write_char('(')?;
                    for (i, t) in results.iter().enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "{t}")?;
                    }
                    f.write_char(')')
                }
            }
            Type::Tuple { elements, .. } => {
                f.write_char('(')?;
                for (i, t) in elements.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{t}")?;
                }
                f.write_char(')')
            }
            Type::Vector {
                shape,
                scalable_dims,
                element,
                ..
            } => {
                f.write_str("vec<")?;
                for (i, &d) in shape.iter().enumerate() {
                    let scalable = scalable_dims.get(i).copied().unwrap_or(false);
                    if scalable {
                        f.write_char('[')?;
                        write_dim(f, d)?;
                        f.write_char(']')?;
                    } else {
                        write_dim(f, d)?;
                    }
                    f.write_char('×')?;
                }
                write!(f, "{element}>")
            }
            Type::Tensor {
                shape,
                element,
                encoding,
                ..
            } => {
                f.write_str("T<")?;
                for &d in shape {
                    write_dim(f, d)?;
                    f.write_char('×')?;
                }
                write!(f, "{element}")?;
                if let Some(enc) = encoding {
                    write!(f, ", {enc}")?;
                }
                f.write_char('>')
            }
            Type::UnrankedTensor { element, .. } => write!(f, "T<*×{element}>"),
            Type::MemRef {
                shape,
                element,
                layout,
                memory_space,
                ..
            } => {
                f.write_str("M<")?;
                for &d in shape {
                    write_dim(f, d)?;
                    f.write_char('×')?;
                }
                write!(f, "{element}")?;
                if let Some(l) = layout {
                    write!(f, ", {l}")?;
                }
                if let Some(m) = memory_space {
                    write!(f, ", space={m}")?;
                }
                f.write_char('>')
            }
            Type::UnrankedMemRef {
                element,
                memory_space,
                ..
            } => {
                write!(f, "M<*×{element}")?;
                if let Some(m) = memory_space {
                    write!(f, ", space={m}")?;
                }
                f.write_char('>')
            }
            Type::None_ { .. } => f.write_str("none"),
            Type::Other { text } => f.write_str(text),
        }
    }
}
/// Renders a compact, less-verbose form of the attribute.
impl Display for Attribute {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Attribute::Integer { value, .. } => write!(f, "{value}"),
            Attribute::Float { value, .. } => write!(f, "{value}"),
            Attribute::Bool { value, .. } => write!(f, "{value}"),
            Attribute::String { value, .. } => write!(f, "{value:?}"),
            Attribute::Type { ty, .. } => write!(f, "{ty}"),
            Attribute::Unit { .. } => f.write_str("unit"),
            Attribute::SymbolRef { text, .. } => f.write_str(text),
            Attribute::DenseArray { data, .. } => write_dense_array(f, data),
            Attribute::Array { elements, .. } => {
                f.write_char('[')?;
                for (i, a) in elements.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{a}")?;
                }
                f.write_char(']')
            }
            Attribute::Dict { entries, .. } => {
                f.write_char('{')?;
                for (i, na) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{na}")?;
                }
                f.write_char('}')
            }
            Attribute::Dense {
                ty, splat, data, ..
            } => {
                if *splat {
                    f.write_str("splat<")?;
                    write_dense_first(f, data)?;
                    write!(f, "> : {ty}")
                } else {
                    f.write_str("dense<")?;
                    write_dense_values(f, data)?;
                    write!(f, "> : {ty}")
                }
            }
            Attribute::DenseString { ty, values, .. } => {
                f.write_str("dense<[")?;
                for (i, s) in values.iter().take(DENSE_PREVIEW).enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{s:?}")?;
                }
                if values.len() > DENSE_PREVIEW {
                    f.write_str(", …")?;
                }
                write!(f, "]> : {ty}")
            }
            Attribute::DenseResource { ty, handle, .. } => {
                write!(f, "resource@{handle} : {ty}")
            }
            Attribute::Sparse {
                ty,
                indices,
                values,
                ..
            } => {
                write!(f, "sparse({indices}, {values}) : {ty}")
            }
            Attribute::AffineMap { text }
            | Attribute::IntegerSet { text }
            | Attribute::StridedLayout { text, .. }
            | Attribute::Distinct { text, .. }
            | Attribute::Other { text } => f.write_str(text),
        }
    }
}
/// Writes a dense-array payload with a per-type tag and a truncated preview.
fn write_dense_array(f: &mut Formatter<'_>, data: &DenseArrayData) -> fmt::Result {
    macro_rules! emit {
        ($tag:literal, $vec:expr) => {{
            f.write_str($tag)?;
            f.write_char('[')?;
            for (i, v) in $vec.iter().take(DENSE_PREVIEW).enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            if $vec.len() > DENSE_PREVIEW {
                f.write_str(", …")?;
            }
            f.write_char(']')?;
        }};
    }
    match data {
        DenseArrayData::Bool(v) => emit!("i1", v),
        DenseArrayData::I8(v) => emit!("i8", v),
        DenseArrayData::I16(v) => emit!("i16", v),
        DenseArrayData::I32(v) => emit!("i32", v),
        DenseArrayData::I64(v) => emit!("i64", v),
        DenseArrayData::F32(v) => emit!("f32", v),
        DenseArrayData::F64(v) => emit!("f64", v),
    }
    Ok(())
}
/// Writes a dense payload as a truncated `[...]` preview of its values.
fn write_dense_values(f: &mut Formatter<'_>, data: &DenseData) -> fmt::Result {
    macro_rules! emit {
        ($vec:expr) => {{
            f.write_char('[')?;
            for (i, v) in $vec.iter().take(DENSE_PREVIEW).enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            if $vec.len() > DENSE_PREVIEW {
                f.write_str(", …")?;
            }
            f.write_char(']')?;
        }};
    }
    match data {
        DenseData::Bool(v) => emit!(v),
        DenseData::I64(v) => emit!(v),
        DenseData::F64(v) => emit!(v),
    }
    Ok(())
}
/// Writes the first element of a dense payload (used for splat values).
fn write_dense_first(f: &mut Formatter<'_>, data: &DenseData) -> fmt::Result {
    match data {
        DenseData::Bool(v) => write!(f, "{}", v.first().copied().unwrap_or(false)),
        DenseData::I64(v) => write!(f, "{}", v.first().copied().unwrap_or(0)),
        DenseData::F64(v) => write!(f, "{}", v.first().copied().unwrap_or(0.0)),
    }
}
/// Renders the entry as `name: value`.
impl Display for NamedAttribute {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.value)
    }
}
/// Renders the value as `%id : type`.
impl Display for Value {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "%{} : {}", self.id, self.ty)
    }
}
/// Renders the block and its operations at indent level 0.
impl Display for Block {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write_block(self, f, 0)
    }
}
/// Renders the region's blocks at indent level 0.
impl Display for Region {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write_region(self, f, 0)
    }
}
/// Renders the operation (and nested regions) at indent level 0.
impl Display for Operation {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write_op(self, f, 0)
    }
}
/// Writes a block label, optional arguments, and its operations.
fn write_block(block: &Block, f: &mut dyn Write, level: usize) -> fmt::Result {
    indent(f, level)?;
    write!(f, "^{}", block.id)?;
    if !block.arguments.is_empty() {
        f.write_char('(')?;
        for (i, a) in block.arguments.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{a}")?;
        }
        f.write_char(')')?;
    }
    f.write_str(":\n")?;
    for op in &block.operations {
        write_op(op, f, level + 1)?;
        f.write_char('\n')?;
    }
    Ok(())
}
/// Writes a region's blocks, omitting the header for a single trivial block.
fn write_region(region: &Region, f: &mut dyn Write, level: usize) -> fmt::Result {
    let skip_header = region.blocks.len() == 1 && region.blocks[0].arguments.is_empty();
    for (bi, block) in region.blocks.iter().enumerate() {
        if skip_header {
            for op in &block.operations {
                write_op(op, f, level)?;
                f.write_char('\n')?;
            }
        } else {
            if bi > 0 {
                f.write_char('\n')?;
            }
            write_block(block, f, level)?;
        }
    }
    Ok(())
}
/// Writes one operation: results, name, operands, attributes, types, regions.
fn write_op(op: &Operation, f: &mut dyn Write, level: usize) -> fmt::Result {
    indent(f, level)?;
    if !op.results.is_empty() {
        for (i, r) in op.results.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "%{}", r.id)?;
        }
        f.write_str(" = ")?;
    }
    f.write_str(&op.name)?;
    if !op.operands.is_empty() {
        f.write_char('(')?;
        for (i, o) in op.operands.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "%{o}")?;
        }
        f.write_char(')')?;
    }
    if !op.properties.is_empty() || !op.attributes.is_empty() {
        f.write_str(" {")?;
        let mut first = true;
        for p in &op.properties {
            if !first {
                f.write_str(", ")?;
            }
            first = false;
            write!(f, "{p}")?;
        }
        for a in &op.attributes {
            if !first {
                f.write_str(", ")?;
            }
            first = false;
            write!(f, "{a}")?;
        }
        f.write_char('}')?;
    }
    if !op.successors.is_empty() {
        f.write_str(" → [")?;
        for (i, s) in op.successors.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "^{s}")?;
        }
        f.write_char(']')?;
    }
    if !op.results.is_empty() {
        f.write_str(" : ")?;
        if op.results.len() == 1 {
            write!(f, "{}", op.results[0].ty)?;
        } else {
            f.write_char('(')?;
            for (i, r) in op.results.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{}", r.ty)?;
            }
            f.write_char(')')?;
        }
    }
    write_op_regions(&op.regions, f, level)
}
/// Writes an operation's regions, compacting the single-empty-region case.
fn write_op_regions(regions: &[Region], f: &mut dyn Write, level: usize) -> fmt::Result {
    if regions.is_empty() {
        return Ok(());
    }
    // Single empty region: render inline `{}` rather than an empty multi-line
    // body so trivial ops with one no-op region stay compact.
    if regions.len() == 1 && regions[0].blocks.is_empty() {
        return f.write_str(" {}");
    }
    if regions.len() == 1 {
        f.write_str(" {\n")?;
        write_region(&regions[0], f, level + 1)?;
        indent(f, level)?;
        f.write_char('}')
    } else {
        f.write_str(" (")?;
        for (i, r) in regions.iter().enumerate() {
            if i > 0 {
                f.write_str(",\n")?;
                indent(f, level)?;
            }
            f.write_str("{\n")?;
            write_region(r, f, level + 1)?;
            indent(f, level)?;
            f.write_char('}')?;
        }
        f.write_char(')')
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn mlir_to_json_str(mlir: &str) -> String {
        let test_name = std::thread::current().name().unwrap_or("unknown_test").replace("::", "_");
        let tmp_mlir = std::env::temp_dir().join(format!("{test_name}_to_json.mlir"));
        let tmp_json = std::env::temp_dir().join(format!("{test_name}_to_json.json"));
        fs::write(&tmp_mlir, mlir).unwrap();
        let status = std::process::Command::new(mlir2json_binary())
            .arg("to-json")
            .arg(&tmp_mlir)
            .arg("-o")
            .arg(&tmp_json)
            .status()
            .unwrap();
        assert!(status.success(), "mlir2json to-json failed");
        fs::read_to_string(&tmp_json).unwrap()
    }
    fn json_to_mlir_str(json: &str) -> String {
        let test_name = std::thread::current().name().unwrap_or("unknown_test").replace("::", "_");
        let tmp_json = std::env::temp_dir().join(format!("{test_name}_from_json.json"));
        let tmp_mlir = std::env::temp_dir().join(format!("{test_name}_from_json.mlir"));
        fs::write(&tmp_json, json).unwrap();
        let status = std::process::Command::new(mlir2json_binary())
            .arg("from-json")
            .arg(&tmp_json)
            .arg("-o")
            .arg(&tmp_mlir)
            .status()
            .unwrap();
        assert!(status.success(), "mlir2json from-json failed");
        fs::read_to_string(&tmp_mlir).unwrap()
    }
    fn remove_location_fields(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                map.remove("location");
                // recurse into all fields
                for v in map.values_mut() {
                    remove_location_fields(v);
                }
            }
            serde_json::Value::Array(arr) => {
                for v in arr {
                    remove_location_fields(v);
                }
            }
            // primitives: do nothing
            _ => {}
        }
    }

    /// Assert that two JSON strings representing MLIR operations are equivalent, ignoring differences in `loc(...)` fields.
    fn assert_json_eq(actual_json: &str, expected_json: &str) {
        let actual_json_rt = Operation::from_json_str(actual_json).unwrap().to_json_str().unwrap();
        let expected_json_rt =
            Operation::from_json_str(expected_json).unwrap().to_json_str().unwrap();
        let mut a = serde_json::from_str(&actual_json_rt).unwrap();
        let mut b = serde_json::from_str(&expected_json_rt).unwrap();
        remove_location_fields(&mut a);
        remove_location_fields(&mut b);
        assert_eq!(
            a, b,
            "JSON values differ:\nActual: {actual_json_rt}\nExpected: {expected_json_rt}"
        );
    }

    /// Assert that two MLIR strings are equivalent, ignoring differences in `loc(...)` fields and whitespace.
    fn assert_mlir_eq(actual_mlir: &str, expected_mlir: &str) {
        fn normalize_mlir(mlir: &str) -> String {
            // Remove loc(...) references inline: loc(#loc1) etc.
            let re_inline_loc = regex::Regex::new(r"\s*loc\([^)]*\)").unwrap();
            // Remove #loc = loc(...) definition lines
            let re_loc_def = regex::Regex::new(r"#\w+\s*=\s*loc\([^)]*\)").unwrap();
            // Remove } loc(...) trailing
            let re_trailing_loc = regex::Regex::new(r"\}\s*loc\([^)]*\)").unwrap();
            let s = re_trailing_loc.replace_all(mlir, "}");
            let s = re_loc_def.replace_all(&s, "");
            let s = re_inline_loc.replace_all(&s, "");
            // Collapse all whitespace (spaces, newlines, tabs) into single space
            let re_ws = regex::Regex::new(r"\s+").unwrap();
            re_ws.replace_all(s.trim(), "").to_string()
        }
        let actual_norm = normalize_mlir(actual_mlir);
        let expected_norm = normalize_mlir(expected_mlir);
        assert_eq!(
            actual_norm, expected_norm,
            "MLIR strings differ:\nActual: {actual_mlir}\nExpected: {expected_mlir}"
        );
    }

    /// Repository root, derived from this crate's location (loader/rust).
    fn repo_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// Load an example through `mlir2json`, parse it into the typed model,
    /// reserialize, and assert it matches the committed golden JSON. This
    /// exercises both the loader and full struct coverage for that example.
    fn check_example_golden(mlir_rel: &str) {
        let root = repo_root();
        let mlir = root.join(mlir_rel);
        let golden = mlir.with_extension("json");
        let actual = Operation::from_mlir_file(&mlir)
            .unwrap_or_else(|e| panic!("loading {}: {e:?}", mlir.display()))
            .to_json_str()
            .unwrap();
        let expected = fs::read_to_string(&golden)
            .unwrap_or_else(|e| panic!("reading golden {}: {e} (run tests/e2e.sh --update)", golden.display()));
        assert_json_eq(&actual, &expected);
    }

    /// Generates one `#[test]` per example so failures are isolated and named.
    macro_rules! example_tests {
        ($($name:ident => $path:literal),* $(,)?) => {
            $(
                #[test]
                fn $name() { check_example_golden($path); }
            )*
        };
    }

    example_tests! {
        arith => "examples/arith/arith.mlir",
        classic => "examples/classic/classic.mlir",
        image_conversion => "examples/image_conversion/image_conversion.mlir",
        scf_if => "examples/scf/scf_if.mlir",
        util => "examples/util/util.mlir",
        vector_norm => "examples/vector_norm/vector_norm.mlir",
        polynomial => "examples/polynomial/polynomial.mlir",
        nmm_2mm => "examples/nmm/2mm.mlir",
        nmm_3mm => "examples/nmm/3mm.mlir",
        nmm_4mm => "examples/nmm/4mm.mlir",
        nmm_5mm => "examples/nmm/5mm.mlir",
        nmm_10mm => "examples/nmm/10mm.mlir",
        nmm_20mm => "examples/nmm/20mm.mlir",
        nmm_40mm => "examples/nmm/40mm.mlir",
        nmm_80mm => "examples/nmm/80mm.mlir",
        nmm_160mm => "examples/nmm/160mm.mlir",
        nmm_40sqmm => "examples/nmm/40sqmm.mlir",
        nmm_80sqmm => "examples/nmm/80sqmm.mlir",
        nmm_160sqmm => "examples/nmm/160sqmm.mlir",
    }

    /// mlir -> json -> mlir -> json should be idempotent (the JSON is stable
    /// across a round-trip), exercising both binary directions from Rust.
    #[test]
    fn round_trip_is_idempotent() {
        let src = "func.func @f(%x: f32) -> f32 {\n  \
                   %c = arith.constant 0.0 : f32\n  \
                   %r = arith.addf %x, %c : f32\n  \
                   return %r : f32\n}\n";
        let json1 = mlir_to_json_str(src);
        let mlir2 = json_to_mlir_str(&json1);
        let json2 = mlir_to_json_str(&mlir2);
        assert_json_eq(&json1, &json2);
    }

    /// `assert_mlir_eq` should treat strings differing only in locations and
    /// whitespace as equal.
    #[test]
    fn mlir_eq_ignores_locations_and_whitespace() {
        let a = r#"%0 = "arith.constant"() {value = 1} : () -> i32 loc("a":1:1)"#;
        let b = "%0 = \"arith.constant\"() {value = 1} : () -> i32";
        assert_mlir_eq(a, b);
    }
}
