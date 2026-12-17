"""Structured waste category information and disposal guidance."""

from __future__ import annotations

WASTE_GUIDANCE: dict[str, dict] = {
    "cardboard": {
        "category": "cardboard",
        "display_name": "Cardboard",
        "recyclable_status": "Widely Recyclable (when clean and dry)",
        "bin_suggestion": "Paper & Cardboard Recycling Bin",
        "description": (
            "Corrugated shipping boxes, packaging cartons, and thick paperboard made from "
            "wood pulp fibers."
        ),
        "common_examples": [
            "Shipping and e-commerce boxes",
            "Cereal and dry-food cartons",
            "Shoe boxes and electronics packaging",
            "Corrugated cardboard dividers",
        ],
        "general_recycling_guidance": [
            "Flatten boxes to save space in recycling bins and collection trucks.",
            "Keep cardboard dry; wet or heavily soiled cardboard degrades fiber quality.",
            "Remove plastic packing inserts, foam, and excess tape where possible.",
        ],
        "local_rules_disclaimer": (
            "Local municipal rules vary on pizza boxes with grease stains, waxed produce boxes, "
            "and curbside size limits. Always verify with your city or campus waste utility."
        ),
        "preparation_tips": [
            "Break down boxes flat before placing in the bin.",
            "Separate food-soaked sections from clean cardboard flaps.",
        ],
    },
    "glass": {
        "category": "glass",
        "display_name": "Glass",
        "recyclable_status": "Widely Recyclable (container glass)",
        "bin_suggestion": "Glass Recycling Bin (or Bottle Bank)",
        "description": (
            "Rigid silica-based packaging such as beverage bottles and food jars. "
            "Container glass can be melted and remolded repeatedly without losing purity."
        ),
        "common_examples": [
            "Beverage and juice bottles",
            "Jam, sauce, and pickle jars",
            "Glass condiment bottles",
            "Cosmetic glass containers",
        ],
        "general_recycling_guidance": [
            "Empty and lightly rinse jars and bottles to prevent food odor and contamination.",
            "Separate metal lids or check whether your local program accepts lids attached.",
            "Do not mix window panes, mirrors, ceramics, or light bulbs with container glass.",
        ],
        "local_rules_disclaimer": (
            "Some municipalities collect glass curbside in a separate crate, while others "
            "require drop-off at color-sorted bottle banks or exclude broken glass."
        ),
        "preparation_tips": [
            "Rinse out residue and shake dry.",
            "Keep bottles intact rather than shattering them before collection.",
        ],
    },
    "metal": {
        "category": "metal",
        "display_name": "Metal",
        "recyclable_status": "Highly Recyclable",
        "bin_suggestion": "Metal / Mixed Container Recycling Bin",
        "description": (
            "Aluminum and steel packaging such as beverage cans, food tins, and clean foil. "
            "Recycling aluminum saves up to 95% of the energy needed to produce virgin metal."
        ),
        "common_examples": [
            "Aluminum soda and sparkling water cans",
            "Tin and steel food cans",
            "Clean aluminum foil and trays",
            "Metal jar lids and bottle caps",
        ],
        "general_recycling_guidance": [
            "Empty liquids and rinse food residue out of tins and cans.",
            "Ball clean aluminum foil into a fist-sized sphere so sorting screens capture it.",
            "Check aerosol cans: only recycle if completely empty and accepted locally.",
        ],
        "local_rules_disclaimer": (
            "Rules differ locally for pressurized aerosol cans, scrap metal hardware, paint tins, "
            "and whether aluminum cans should be crushed (some optical sorters prefer uncrushed cans)."
        ),
        "preparation_tips": [
            "Rinse soup or vegetable tins before disposal.",
            "Tuck sharp tin lids inside the can or dispose safely.",
        ],
    },
    "paper": {
        "category": "paper",
        "display_name": "Paper",
        "recyclable_status": "Widely Recyclable (when clean and unlaminated)",
        "bin_suggestion": "Paper Recycling Bin",
        "description": (
            "Office paper, newspapers, magazines, notebooks, and clean paper bags. "
            "Clean paper fibers can typically be repulped several times."
        ),
        "common_examples": [
            "Printer and notebook paper",
            "Newspapers and flyers",
            "Magazines and catalogs",
            "Envelopes and kraft paper bags",
        ],
        "general_recycling_guidance": [
            "Keep paper clean, dry, and free of food or oil contamination.",
            "Remove plastic spiral bindings or heavy plastic report covers.",
            "Avoid recycling thermal receipts, tissues, napkins, or laminated paper.",
        ],
        "local_rules_disclaimer": (
            "Local rules determine whether shredded paper must be bagged in paper, "
            "and whether windowed envelopes or glossy flyers are accepted in mixed paper."
        ),
        "preparation_tips": [
            "Stack loose sheets flat or place shredded paper as directed locally.",
            "Keep paper separate from wet organic or liquid waste.",
        ],
    },
    "plastic": {
        "category": "plastic",
        "display_name": "Plastic",
        "recyclable_status": "Conditionally Recyclable (depends on resin code & local facility)",
        "bin_suggestion": "Plastic / Container Recycling Bin (check resin code)",
        "description": (
            "Synthetic polymer packaging including PET (#1) bottles, HDPE (#2) jugs, and "
            "various rigid or film plastics. Recyclability varies significantly by polymer type."
        ),
        "common_examples": [
            "Water and soda bottles (PET #1)",
            "Milk jugs and detergent bottles (HDPE #2)",
            "Yogurt tubs and food containers (PP #5)",
            "Plastic caps, cups, and packaging films",
        ],
        "general_recycling_guidance": [
            "Check the resin identification number (#1-#7) stamped on the bottom.",
            "Empty and rinse containers so residue does not contaminate entire bales.",
            "Never place loose plastic bags or film wrap in curbside single-stream bins unless allowed.",
        ],
        "local_rules_disclaimer": (
            "Plastic acceptance is highly location-dependent: many facilities accept #1 and #2 "
            "bottles/jugs only, while #3-#7, black plastics, and plastic films often require special drop-off."
        ),
        "preparation_tips": [
            "Empty liquids completely and replace caps if your local facility advises.",
            "Return clean plastic films/bags to grocery store drop-off bins where available.",
        ],
    },
    "trash": {
        "category": "trash",
        "display_name": "Trash (General / Non-Recyclable)",
        "recyclable_status": "Non-Recyclable (General Landfill / Waste-to-Energy)",
        "bin_suggestion": "General Waste / Landfill Bin",
        "description": (
            "Mixed-material items, contaminated packaging, wrappers, or non-recyclable objects "
            "that cannot be processed safely by standard material recovery facilities."
        ),
        "common_examples": [
            "Multi-layer snack wrappers and chip bags",
            "Heavily food-soiled disposables",
            "Mixed-material composite packaging",
            "Broken ceramics, tissues, and non-recyclable plastics",
        ],
        "general_recycling_guidance": [
            "Keep non-recyclable items out of recycling bins to avoid 'wish-cycling' contamination.",
            "Check if specialized take-back programs exist for textiles, batteries, or e-waste.",
            "When uncertain between recycling and trash, verify locally before placing in recycling.",
        ],
        "local_rules_disclaimer": (
            "Some cities offer waste-to-energy incineration, specialized drop-off for textiles or "
            "multi-layer pouches, or compostable-only organics bins. Follow local authority lists."
        ),
        "preparation_tips": [
            "Double-check that the item has no clean recyclable components before discarding.",
            "Never place batteries, electronics, or hazardous chemicals in regular trash.",
        ],
    },
}


def get_guidance_for_category(category: str) -> dict:
    """Return waste guidance dictionary for a known category."""
    key = category.lower()
    if key not in WASTE_GUIDANCE:
        raise KeyError(f"Unknown waste category: {category}")
    return WASTE_GUIDANCE[key]


def get_all_guidance(classes: list[str] | None = None) -> list[dict]:
    """Return ordered list of guidance items matching model classes."""
    order = classes if classes else list(WASTE_GUIDANCE.keys())
    return [WASTE_GUIDANCE[c.lower()] for c in order if c.lower() in WASTE_GUIDANCE]
