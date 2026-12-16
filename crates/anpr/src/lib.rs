//! Argus ANPR library: upload decode, vehicle detection, Fast-ALPR, RapidOCR,
//! Indian plate rules and the `/recognize` HTTP service.
//!
//! Every module is declared here up front (Task 0.2) so later tasks only edit
//! files inside their own module.

pub mod api_types;
pub mod config;
pub mod detector;
pub mod fast_alpr;
pub mod http;
pub mod image_input;
pub mod imgops;
pub mod models;
pub mod pipeline;
pub mod plate_rules;
pub mod rapidocr;
pub mod service;
pub mod spatial;
