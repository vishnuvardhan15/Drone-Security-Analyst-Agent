"""Frame analyzer: text description -> structured detections."""

from dsa.models import ObjectCategory


def test_truck_logged_correctly(parse):
    (d,) = parse("Blue Ford F150 pickup truck entering through the main gate")
    assert d.category == ObjectCategory.VEHICLE
    assert d.object_type == "truck"
    assert (d.color, d.make, d.model) == ("blue", "Ford", "F-150")
    assert d.action == "enter"
    assert d.zone == "main_gate"
    assert d.label == "Blue Ford F-150"


def test_assignment_style_short_description(parse):
    (d,) = parse("Blue truck at gate")
    assert (d.object_type, d.color, d.zone, d.action) == ("truck", "blue", "main_gate", None)


def test_model_implies_vehicle_type_without_noun(parse):
    (d,) = parse("Blue Ford F150 at garage")
    assert d.object_type == "truck" and d.zone == "garage"


def test_person_with_clothing_and_action(parse):
    (d,) = parse("Person in dark hoodie lingering at the main gate")
    assert d.category == ObjectCategory.PERSON
    assert d.attributes == ["dark hoodie"]
    assert d.action == "loiter"
    assert d.label == "Person in dark hoodie"


def test_role_and_clothing(parse):
    dets = parse("Courier in yellow vest carrying a package to the front door", telemetry_zone="driveway")
    person = next(d for d in dets if d.category == ObjectCategory.PERSON)
    package = next(d for d in dets if d.object_type == "package")
    assert person.attributes == ["courier", "yellow vest"]
    assert person.action == "carry"
    assert person.zone == "driveway"  # no zone named -> telemetry zone
    assert package.category == ObjectCategory.OBJECT


def test_groups_are_counted(parse):
    (d,) = parse("Two workers unloading boxes at the warehouse loading dock")
    assert d.count == 2 and d.object_type == "person" and d.zone == "warehouse"


def test_most_relevant_action_wins(parse):
    (d,) = parse("Person in black jacket climbing back over the perimeter fence and leaving")
    assert d.action == "climb"
    assert d.zone == "perimeter_fence"


def test_zone_names_are_not_read_as_verbs(parse):
    dets = parse("Two people walking to the silver Honda City in the parking lot")
    car = next(d for d in dets if d.category == ObjectCategory.VEHICLE)
    assert car.action is None  # "parking lot" must not become the action "park"
    assert (car.make, car.model, car.color) == ("Honda", "City", "silver")


def test_ambiguous_model_needs_make(parse):
    assert parse("Walking around the city centre") == []


def test_empty_and_negated_scenes(parse):
    assert parse("Main gate closed, no activity") == []
    assert parse("No vehicles at the gate") == []
    assert parse("Driveway clear, no activity") == []


def test_hazard_detection(parse):
    (d,) = parse("Smoke rising from the warehouse roof vent")
    assert d.category == ObjectCategory.HAZARD and d.object_type == "smoke" and d.zone == "warehouse"


def test_vehicle_cues(parse):
    (d,) = parse("Black sedan with headlights off parked near the perimeter fence")
    assert d.object_type == "car" and "headlights off" in d.attributes and d.action == "park"


def test_llm_analyzer_uses_structured_output_and_falls_back(property_map):
    from datetime import datetime

    from dsa.models import Frame
    from dsa.perception.llm_parser import LLMFrameAnalyzer, _LLMDetection, _LLMFrame

    class FakeStructured:
        def __init__(self, fail):
            self.fail = fail

        def invoke(self, messages):
            if self.fail:
                raise TimeoutError("LLM timeout")
            return _LLMFrame(detections=[_LLMDetection(object_type="truck", category="vehicle", color="Blue",
                                                       make="Ford", model="F-150", action="enter",
                                                       zone="main gate")])

    class FakeModel:
        def __init__(self, fail=False):
            self.fail = fail

        def with_structured_output(self, schema):
            return FakeStructured(self.fail)

    frame = Frame(frame_id=1, ts=datetime(2026, 12, 1), description="A blue Ford F150 drives in through the gate")
    (d,) = LLMFrameAnalyzer(FakeModel(), property_map).analyze(frame)
    assert (d.color, d.model, d.zone, d.action) == ("blue", "F-150", "main_gate", "enter")

    broken = LLMFrameAnalyzer(FakeModel(fail=True), property_map)
    dets = broken.analyze(frame)  # falls back to the offline parser
    assert dets and dets[0].object_type == "truck" and broken.failures == 1
