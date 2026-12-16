//! Parse raw YOLO detections, clamp boxes, deduplicate, and count humans.

use std::fmt;

use serde::{Deserialize, Serialize};
use tracing::warn;

use super::DetectorError;
use super::bbox::BoundingBox;
use super::constants::{
    MAX_DETECTIONS, MIN_VEHICLE_BOX_AREA_RATIO, PERSON_CLASS_ID, VEHICLE_CONTAINMENT_THRESH,
    VEHICLE_IOU_THRESH,
};
use super::geometry::clamp_box_f32;

/// Vehicle categories detected by YOLO26n (mapped from COCO class IDs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VehicleType {
    Bicycle,
    Car,
    Motorcycle,
    Bus,
    Truck,
}

impl VehicleType {
    /// Map a COCO class ID (`1, 2, 3, 5, 7`) to a `VehicleType`.
    #[must_use]
    pub const fn from_class_id(cls: usize) -> Option<Self> {
        match cls {
            1 => Some(Self::Bicycle),
            2 => Some(Self::Car),
            3 => Some(Self::Motorcycle),
            5 => Some(Self::Bus),
            7 => Some(Self::Truck),
            _ => None,
        }
    }

    /// Lowercase canonical vehicle label matching the Python API contract.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bicycle => "bicycle",
            Self::Car => "car",
            Self::Motorcycle => "motorcycle",
            Self::Bus => "bus",
            Self::Truck => "truck",
        }
    }
}

impl fmt::Display for VehicleType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single post-NMS YOLO detection in original image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawDetection {
    pub cls: usize,
    pub conf: f32,
    pub xyxy: [f32; 4],
}

/// Deduplicate overlapping vehicle candidates greedily by confidence, then sort
/// survivors descending by bounding-box area.
#[must_use]
pub fn dedup_vehicles(
    mut candidates: Vec<(f32, VehicleType, BoundingBox)>,
) -> Vec<(VehicleType, BoundingBox)> {
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut deduped: Vec<(VehicleType, BoundingBox)> = Vec::new();
    for (_, v_type, bbox) in candidates {
        let overlaps = deduped.iter().any(|(_, existing)| {
            bbox.iou(*existing) > VEHICLE_IOU_THRESH
                || existing.contains(bbox, VEHICLE_CONTAINMENT_THRESH)
                || bbox.contains(*existing, VEHICLE_CONTAINMENT_THRESH)
        });
        if !overlaps {
            deduped.push((v_type, bbox));
        }
    }
    deduped.sort_by_key(|item| std::cmp::Reverse(item.1.area()));
    deduped
}

/// Filter, clamp, deduplicate, and area-sort vehicle detections from raw YOLO output.
pub fn parse_detections(
    detections: &[RawDetection],
    width: u32,
    height: u32,
    vehicle_conf_thresh: f32,
) -> Result<Vec<(VehicleType, BoundingBox)>, DetectorError> {
    let w_i32 = i32::try_from(width).map_err(|_| DetectorError::InvalidDimensions {
        width: i32::MAX,
        height: i32::try_from(height).unwrap_or(i32::MAX),
    })?;
    let h_i32 = i32::try_from(height).map_err(|_| DetectorError::InvalidDimensions {
        width: w_i32,
        height: i32::MAX,
    })?;
    if w_i32 <= 0 || h_i32 <= 0 {
        return Err(DetectorError::InvalidDimensions {
            width: w_i32,
            height: h_i32,
        });
    }

    if detections.len() > MAX_DETECTIONS {
        warn!(
            count = detections.len(),
            cap = MAX_DETECTIONS,
            "[bounds] detections exceed cap; processing first {MAX_DETECTIONS}"
        );
    }

    let min_v_area = MIN_VEHICLE_BOX_AREA_RATIO * (f64::from(width) * f64::from(height));
    let mut candidates = Vec::new();

    for det in detections.iter().take(MAX_DETECTIONS) {
        let Some(v_type) = VehicleType::from_class_id(det.cls) else {
            continue;
        };
        if !det.conf.is_finite() || det.conf < vehicle_conf_thresh {
            continue;
        }
        if let Some(bbox) = clamp_box_f32(det.xyxy, w_i32, h_i32)?
            && (bbox.area() as f64) >= min_v_area
        {
            candidates.push((det.conf, v_type, bbox));
        }
    }

    Ok(dedup_vehicles(candidates))
}

/// Count `person` (class 0) detections at or above `conf_thresh` within the
/// `MAX_DETECTIONS` bound.
#[must_use]
pub fn count_humans(detections: &[RawDetection], conf_thresh: f32) -> usize {
    detections
        .iter()
        .take(MAX_DETECTIONS)
        .filter(|det| det.cls == PERSON_CLASS_ID && det.conf.is_finite() && det.conf >= conf_thresh)
        .count()
}
