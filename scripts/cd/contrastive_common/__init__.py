"""Public method names and generation protocols for contrastive decoding."""

SCHEMA_VERSION = 5
GENERATION_PROTOCOLS = {
    "VKCD": "vkcd-fixed-branches-1",
    "TCD": "tcd-main-fps-batch-1",
    "SEASON": "season-main-fps-batch-1",
}
METHODS = tuple(GENERATION_PROTOCOLS)
