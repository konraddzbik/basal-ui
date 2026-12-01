"""Collaborators shared by UI route groups."""

from dataclasses import dataclass


@dataclass
class AppContext:
    fleet: object
    settings: object
    stats: object
    hardware_fn: object
    memory_providers: object
    feature_refusal: object = None
    all_variants: object = None
    find_variant: object = None
    check_attached_calibration: object = None
    prepare: object = None
    attached_uncalibrated: object = None
    full_status: object = None
    hw: object = None
    inspectable: object = None
    finetune_manager: object = None
    calibration_settings: object = None
    resolve_shipped_calibration: object = None
    adapter_calibration_summary: object = None
    attached_calibration_error: object = None
    settings_mod: object = None
    catalog_fn: object = None
    gateway: object = None
    inspector: object = None
    decision_server_lock: object = None
    preset_fetch_manager: object = None
    examples_fn: object = None
    downloaded: object = None
    calibration_fit_settings: object = None
    calibrations_response: object = None
    schedules: object = None
    validate_schedule: object = None
    addon_manager: object = None
    backend_manager: object = None
    ui_version_fn: object = None
    fetch_manager: object = None
    history: object = None
