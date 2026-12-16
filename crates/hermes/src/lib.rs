//! Hermes weighbridge library: scale, stability, sessions, cameras, Janus
//! upload, outbox, admin console, Wi-Fi and captive portal.
//!
//! This crate never links ONNX Runtime; ANPR is reached through a trait.
//! Every module is declared here up front (Task 0.2) so later tasks only edit
//! files inside their own module.

pub mod anpr;
pub mod app;
pub mod camera;
pub mod config;
pub mod crop;
pub mod db;
pub mod janus;
pub mod led;
pub mod outbox;
pub mod portal;
pub mod scale;
pub mod session;
pub mod stability;
pub mod telemetry;
pub mod timings;
pub mod web;
pub mod wifi;
pub mod wifi_vault;
