"""Vocabulary used by the offline text analyzer and the offline agent.

This lexicon was first drafted with an AI assistant (Claude) from the
prompt "list the nouns, colours, vehicle makes/models and verbs a security
camera caption could contain, mapped to canonical labels", then reviewed
and trimmed by hand. Keeping it in one module makes it easy to extend.
"""

from __future__ import annotations

from ..models import ObjectCategory

COLORS = {
    "red": "red", "maroon": "red", "blue": "blue", "navy": "blue", "black": "black",
    "dark": "dark", "white": "white", "silver": "silver", "grey": "grey", "gray": "grey",
    "green": "green", "yellow": "yellow", "orange": "orange", "brown": "brown",
    "beige": "beige", "gold": "gold", "purple": "purple", "pink": "pink",
}

# make -> {model alias -> (canonical model, implied object type)}
VEHICLE_MODELS: dict[str, dict[str, tuple[str, str]]] = {
    "ford": {
        "f150": ("F-150", "truck"), "f-150": ("F-150", "truck"), "f 150": ("F-150", "truck"),
        "ranger": ("Ranger", "truck"), "mustang": ("Mustang", "car"), "explorer": ("Explorer", "suv"),
        "endeavour": ("Endeavour", "suv"),
    },
    "toyota": {
        "camry": ("Camry", "car"), "corolla": ("Corolla", "car"), "innova": ("Innova", "car"),
        "hilux": ("Hilux", "truck"), "fortuner": ("Fortuner", "suv"), "tacoma": ("Tacoma", "truck"),
    },
    "honda": {"civic": ("Civic", "car"), "city": ("City", "car"), "accord": ("Accord", "car"), "cr-v": ("CR-V", "suv")},
    "tesla": {"model 3": ("Model 3", "car"), "model y": ("Model Y", "suv"), "model s": ("Model S", "car"),
              "cybertruck": ("Cybertruck", "truck")},
    "mahindra": {"scorpio": ("Scorpio", "suv"), "thar": ("Thar", "suv"), "bolero": ("Bolero", "suv")},
    "hyundai": {"creta": ("Creta", "suv"), "i20": ("i20", "car"), "verna": ("Verna", "car")},
    "maruti": {"swift": ("Swift", "car"), "dzire": ("Dzire", "car"), "ertiga": ("Ertiga", "car")},
    "chevrolet": {"silverado": ("Silverado", "truck"), "tahoe": ("Tahoe", "suv")},
    "tata": {"nexon": ("Nexon", "suv"), "ace": ("Ace", "truck")},
}
MAKE_DISPLAY = {m: m.capitalize() for m in VEHICLE_MODELS}

# surface noun -> (canonical object type, category)
OBJECT_NOUNS: dict[str, tuple[str, ObjectCategory]] = {
    # vehicles
    "pickup truck": ("truck", ObjectCategory.VEHICLE), "pickup": ("truck", ObjectCategory.VEHICLE),
    "truck": ("truck", ObjectCategory.VEHICLE), "lorry": ("truck", ObjectCategory.VEHICLE),
    "car": ("car", ObjectCategory.VEHICLE), "sedan": ("car", ObjectCategory.VEHICLE),
    "hatchback": ("car", ObjectCategory.VEHICLE), "suv": ("suv", ObjectCategory.VEHICLE),
    "jeep": ("suv", ObjectCategory.VEHICLE), "van": ("van", ObjectCategory.VEHICLE),
    "minivan": ("van", ObjectCategory.VEHICLE), "delivery van": ("van", ObjectCategory.VEHICLE),
    "motorcycle": ("motorcycle", ObjectCategory.VEHICLE), "motorbike": ("motorcycle", ObjectCategory.VEHICLE),
    "scooter": ("motorcycle", ObjectCategory.VEHICLE), "bicycle": ("bicycle", ObjectCategory.VEHICLE),
    "bike": ("bicycle", ObjectCategory.VEHICLE), "bus": ("bus", ObjectCategory.VEHICLE),
    "forklift": ("forklift", ObjectCategory.VEHICLE), "vehicle": ("vehicle", ObjectCategory.VEHICLE),
    # people
    "person": ("person", ObjectCategory.PERSON), "people": ("person", ObjectCategory.PERSON),
    "persons": ("person", ObjectCategory.PERSON), "man": ("person", ObjectCategory.PERSON),
    "men": ("person", ObjectCategory.PERSON), "woman": ("person", ObjectCategory.PERSON),
    "women": ("person", ObjectCategory.PERSON), "individual": ("person", ObjectCategory.PERSON),
    "figure": ("person", ObjectCategory.PERSON), "intruder": ("person", ObjectCategory.PERSON),
    "stranger": ("person", ObjectCategory.PERSON), "visitor": ("person", ObjectCategory.PERSON),
    "child": ("person", ObjectCategory.PERSON), "kid": ("person", ObjectCategory.PERSON),
    "pedestrian": ("person", ObjectCategory.PERSON), "worker": ("person", ObjectCategory.PERSON),
    "workers": ("person", ObjectCategory.PERSON), "guard": ("person", ObjectCategory.PERSON),
    "security guard": ("person", ObjectCategory.PERSON), "courier": ("person", ObjectCategory.PERSON),
    "delivery person": ("person", ObjectCategory.PERSON), "gardener": ("person", ObjectCategory.PERSON),
    # animals
    "dog": ("dog", ObjectCategory.ANIMAL), "cat": ("cat", ObjectCategory.ANIMAL),
    "deer": ("deer", ObjectCategory.ANIMAL), "fox": ("fox", ObjectCategory.ANIMAL),
    "cow": ("cow", ObjectCategory.ANIMAL), "monkey": ("monkey", ObjectCategory.ANIMAL),
    "bird": ("bird", ObjectCategory.ANIMAL), "birds": ("bird", ObjectCategory.ANIMAL),
    # hazards
    "smoke": ("smoke", ObjectCategory.HAZARD), "fire": ("fire", ObjectCategory.HAZARD),
    "flames": ("fire", ObjectCategory.HAZARD), "flooding": ("flood", ObjectCategory.HAZARD),
    "water leak": ("flood", ObjectCategory.HAZARD),
    # objects
    "package": ("package", ObjectCategory.OBJECT), "parcel": ("package", ObjectCategory.OBJECT),
    "box": ("box", ObjectCategory.OBJECT), "boxes": ("box", ObjectCategory.OBJECT),
    "bag": ("bag", ObjectCategory.OBJECT), "backpack": ("bag", ObjectCategory.OBJECT),
    "ladder": ("ladder", ObjectCategory.OBJECT), "pallets": ("pallet", ObjectCategory.OBJECT),
}

# Role words that also carry meaning as an attribute of a person.
PERSON_ROLES = {
    "intruder": "intruder", "worker": "worker", "workers": "worker", "guard": "guard",
    "security guard": "guard", "courier": "courier", "delivery person": "courier",
    "gardener": "gardener", "visitor": "visitor", "child": "child", "kid": "child",
}

# Nouns that are only "context" inside a person/vehicle scene and should not be
# logged as standalone objects (e.g. "unloading boxes", "moving pallets").
CONTEXT_ONLY_OBJECTS = {"box", "pallet"}

# Clothing words used after "in"/"wearing" to describe a person.
CLOTHING = {
    "hoodie", "jacket", "shirt", "t-shirt", "vest", "coat", "cap", "hat", "uniform",
    "helmet", "mask", "dress", "sweater", "raincoat", "kurta", "saree",
}

# surface verb phrase -> canonical action (longest phrases matched first)
ACTIONS: dict[str, str] = {
    # entering / leaving
    "entering": "enter", "enters": "enter", "entered": "enter", "arriving": "enter", "arrives": "enter",
    "arrived": "enter", "pulling in": "enter", "pulls in": "enter", "driving in": "enter", "drives in": "enter",
    "coming in": "enter",
    "leaving": "exit", "leaves": "exit", "left through": "exit", "exiting": "exit", "exits": "exit",
    "departing": "exit", "departs": "exit", "driving away": "exit", "drives away": "exit",
    "walking away": "exit", "driving out": "exit",
    # stationary
    "parked": "park", "parking": "park", "stopped": "park", "stationary": "park", "idling": "idle",
    "engine running": "idle",
    "standing": "stand", "waiting": "stand", "sitting": "stand", "crouching": "stand",
    "loitering": "loiter", "lingering": "loiter", "pacing": "loiter", "hanging around": "loiter",
    "lurking": "loiter",
    # movement
    "walking": "walk", "walks": "walk", "running": "run", "runs": "run", "sprinting": "run",
    "driving": "drive", "reversing": "drive", "moving": "move", "driving past": "pass",
    "passing": "pass", "grazing": "graze",
    # suspicious
    "climbing": "climb", "climbs": "climb", "scaling": "climb", "jumping over": "climb",
    "trying the door": "tamper", "trying the door handle": "tamper", "forcing": "tamper",
    "breaking": "tamper", "tampering": "tamper", "prying": "tamper", "looking through": "peer",
    "peering": "peer", "looking into": "peer",
    # work / delivery
    "carrying": "carry", "delivering": "deliver", "left at": "deliver", "dropping off": "deliver",
    "unloading": "work", "loading": "work", "trimming": "work", "opening": "open", "inspecting": "inspect",
    "rising": "rise", "spreading": "rise", "burning": "rise",
}

# Words that negate a scene ("no activity", "no vehicles").
EMPTY_SCENE_PHRASES = ("no activity", "all clear", "nothing unusual", "no movement", "no one")

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "several": 3, "a group of": 3}

# Query-side synonym expansion for search ("truck" should also find "pickup").
SEARCH_SYNONYMS: dict[str, list[str]] = {
    "truck": ["truck", "pickup", "f150", "lorry"],
    "car": ["car", "sedan", "hatchback", "civic", "city", "camry"],
    "person": ["person", "man", "woman", "people", "guard", "courier", "worker", "gardener", "intruder"],
    "people": ["person", "man", "woman", "people", "guard", "courier", "worker", "gardener"],
    "vehicle": ["truck", "car", "van", "suv", "sedan", "pickup", "motorcycle"],
    "animal": ["dog", "cat", "deer", "fox", "bird"],
    "fire": ["fire", "smoke", "flames"],
    "someone": ["person"], "anyone": ["person"], "somebody": ["person"], "intruder": ["person", "climbing"],
    "jumping": ["climbing"], "jump": ["climbing"], "jumped": ["climbing"], "hopping": ["climbing"],
    "break": ["tampering", "trying the door"], "lingering": ["loitering", "standing"],
}
