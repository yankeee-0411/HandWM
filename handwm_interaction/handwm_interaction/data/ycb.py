"""The 21 DexYCB objects: ids, names, catalog masses and detector prompts.

Masses are the published YCB object-set catalog values (kg).
"""


YCB_NAMES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}


YCB_MASS_KG = {
    "002_master_chef_can": 0.414, "003_cracker_box": 0.411, "004_sugar_box": 0.514,
    "005_tomato_soup_can": 0.349, "006_mustard_bottle": 0.603, "007_tuna_fish_can": 0.171,
    "008_pudding_box": 0.187, "009_gelatin_box": 0.097, "010_potted_meat_can": 0.37,
    "011_banana": 0.066, "019_pitcher_base": 0.178, "021_bleach_cleanser": 1.131,
    "024_bowl": 0.147, "025_mug": 0.118, "035_power_drill": 0.895, "036_wood_block": 0.729,
    "037_scissors": 0.082, "040_large_marker": 0.0158, "051_large_clamp": 0.125,
    "052_extra_large_clamp": 0.202, "061_foam_brick": 0.028,
}


def target_mass_kg(model_dir):
    if model_dir not in YCB_MASS_KG:
        raise KeyError(f"no sourced real-world mass for {model_dir!r} -- add one to "
                        "YCB_MASS_KG before simulating this object")
    return YCB_MASS_KG[model_dir]


def target_mass_kg_by_id(ycb_id):
    return target_mass_kg(YCB_NAMES[ycb_id])


# Text prompt given to Grounding DINO for each ycb_id.
DETECTION_PROMPTS = dict(zip(range(1, 22), [
    'large metal food can', 'cracker box', 'sugar box', 'tomato soup can',
    'yellow mustard bottle', 'small tuna can', 'pudding box', 'gelatin dessert box',
    'rectangular canned meat tin', 'banana', 'plastic pitcher jug', 'bleach bottle',
    'bowl', 'mug', 'power drill', 'wooden block', 'scissors', 'large marker pen',
    'clamp', 'extra large clamp', 'foam brick']))
