//! IloPaint's binding to `origiri-appearance`.

use crate::Tokens;

origiri_appearance::bind_tokens!(pub Theme = Tokens);

/// IloPaint's theme state, shown on its windows.
pub type Appearance = origiri_appearance::Appearance<Theme>;
