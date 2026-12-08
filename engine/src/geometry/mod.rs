/// geometry module source file.
/// declares child modules and exports them.
/// pub mod pbc; makes the module public. You can write geometry::pbc::wrap_pbc(...).
/// pub use pbc::*; re-exports the module’s public items into geometry. You can also write geometry::wrap_pbc(...).
pub mod pbc;
pub use pbc::*;
