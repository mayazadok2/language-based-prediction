"""The 23 Cookie Theft content information units (CIUs; Mueller et al., 2018).

IRAP scores each item with its own yes/no prompt (``prompts/ciu_prompts.csv``,
same order). WRAP's transcribers coded them in the ``.cha`` files as ``[+ N]``
postcodes, where N is the item's 1-based position in this list.
"""

#: (category, item), in postcode order.
CIU_ITEMS: list[tuple[str, str]] = [
    ("Subjects", "boy"),
    ("Subjects", "girl"),
    ("Subjects", "woman"),
    ("Places", "kitchen"),
    ("Places", "exterior area visible through the window"),
    ("Objects", "cookie"),
    ("Objects", "jar"),
    ("Objects", "stool"),
    ("Objects", "sink"),
    ("Objects", "plate"),
    ("Objects", "dishcloth"),
    ("Objects", "water"),
    ("Objects", "window"),
    ("Objects", "cupboard"),
    ("Objects", "dishes"),
    ("Objects", "curtains"),
    ("Actions / events", "boy taking or stealing"),
    ("Actions / events", "boy or stool falling"),
    ("Actions / events", "woman drying or washing dishes/plate"),
    ("Actions / events", "water overflowing or spilling"),
    ("Actions / events", "action performed by the girl"),
    ("Actions / events", "woman unconcerned by the overflowing"),
    ("Actions / events", "woman indifferent to children"),
]

#: The annotation column of each item, in the same order (the ``variable`` column
#: of ``prompts/ciu_prompts.csv``).
CIU_COLUMNS: list[str] = [
    "ciu_boy", "ciu_girl", "woman", "ciu_kitchen",
    "ciu_exterior_area_visible_through_the_window",
    "cookie", "jar", "stool", "sink", "plate", "dishcloth", "water", "window",
    "cupboard", "dishes", "curtains",
    "boy_taking_or_stealing", "boy_or_stool_falling",
    "woman_drying_or_washing_dishes_plate", "water_overflowing_or_spilling",
    "action_performed_by_the_girl", "woman_unconcerned_by_the_overflowing",
    "woman_indifferent_to_children",
]

assert len(CIU_ITEMS) == len(CIU_COLUMNS) == 23
