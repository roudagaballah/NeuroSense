"""Deterministic decision-support guidance per predicted class."""
GUIDE = {
 "Normal": ("Routine", ["Continue routine condition monitoring", "Inspect at the normal maintenance interval"], ["Keep the preventive schedule", "Trend future vibration readings"], "No fault class was predicted, so keep watching for change."),
 "Inner_Race": ("High", ["Check the inner race for wear or localized defects", "Check shaft condition, mounting and alignment"], ["Review operating conditions", "Plan replacement if inspection confirms damage"], "The vibration pattern matched the inner race fault class."),
 "Outer_Race": ("High", ["Check the outer race and housing for damage", "Check mounting and seating"], ["Review lubrication practice", "Review operating conditions"], "The vibration pattern matched the outer race fault class."),
 "Ball": ("High", ["Check rolling elements for damage or wear", "Check the cage and assembly"], ["Review lubrication and contamination control", "Replace if damage is confirmed"], "The vibration pattern matched the ball fault class."),
}
DISCLAIMER = "Decision support only. Physical inspection is required to confirm mechanical condition."

def is_uncertain(r: dict) -> bool:
    # Display heuristic, not a calibrated threshold.
    return r["prediction_score"] < 0.6 or r["window_agreement"] < 0.6

def advice(r: dict) -> dict:
    priority, inspect, prevent, why = GUIDE[r["predicted_class"]]
    if is_uncertain(r):
        priority = "Verify first"
        inspect = ["Repeat the measurement and inspect further before acting"] + inspect
    return {"priority": priority, "inspect": inspect, "prevent": prevent, "why": why}
