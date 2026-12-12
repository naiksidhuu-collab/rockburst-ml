# Map dataset columns. Edit if the downloaded file uses different headers.
COLUMNS = {
    "features": ["D1", "D2", "D3", "D4", "D5", "D6", "D7"],
    "label": "Rockburst",
}
FEATURE_NAMES = {
    "D1": "Cumulative events", "D2": "log cumulative energy", "D3": "log cumulative apparent volume",
    "D4": "Event rate", "D5": "log energy rate", "D6": "log apparent-volume rate", "D7": "Incubation time",
}
CLASS_ORDER = ["None", "Slight", "Moderate", "Intense"]
SEED = 42
