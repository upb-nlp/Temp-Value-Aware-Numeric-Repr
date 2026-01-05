from typing import Literal
import json
import copy

class StringMetrics:
    def __init__(self):
        self._set_default_read_direct()
        
    def _set_default_read_direct(self) -> None:
        self.default_read_direct: dict[Literal["Integer", "Float", "Fraction", "ScientificNotation"], list[Literal['left', 'right']]] = {}
        self.default_read_direct["Integer"] = ["right"]
        self.default_read_direct["Float"] = ["right", "left"]
        self.default_read_direct["Fraction"] = ["right", "right"]
        self.default_read_direct["ScientificNotation"] = ["right", "left", "right"]

    def _clean_str_and_part(self, str_: str, number_type: Literal["Integer", "Float", "Fraction", "ScientificNotation"]) -> list[str]:
        try:
            if number_type == "Integer":
                return ["".join([c for c in str_ if c.isdigit()])]
            elif number_type == "Float":
                parts = str_.split(".")
                return ["".join([c for c in parts[0] if c.isdigit()]), "".join([c for c in parts[1] if c.isdigit()])]
            elif number_type == "Fraction":
                parts = str_.split("/")
                return ["".join([c for c in parts[0] if c.isdigit()]), "".join([c for c in parts[1] if c.isdigit()])]
            elif number_type == "ScientificNotation":
                parts = str_.split("e")
                parts = parts[0].split(".") + [parts[1]]
                return ["".join([c for c in parts[0] if c.isdigit()]), "".join([c for c in parts[1] if c.isdigit()]), "".join([c for c in parts[2] if c.isdigit()])]
            else:
                raise ValueError(f"Invalid number type {number_type}")
        except IndexError as e:
            return [""] * 1 if number_type == "Integer" else ([""] * 2 if number_type in ["Float", "Fraction"] else [""] * 3)

    def __call__(self, pred_str: str, gt_str: str, expected_type: Literal["Integer", "Float", "Fraction", "ScientificNotation"]):
        pred_parts = self._clean_str_and_part(pred_str, expected_type)
        gt_parts = self._clean_str_and_part(gt_str, expected_type)
        exact_match = int(pred_parts == gt_parts)
        read_direct = self.default_read_direct[expected_type]
        digit_match_c = 0
        for pred_p, gt_p, direct in zip(pred_parts, gt_parts, read_direct):
            if direct == "right":
                pred_p = pred_p[::-1]
                gt_p = gt_p[::-1]
            digit_match_c += sum([int(p == g) for p, g in zip(pred_p, gt_p)])
        digit_match = digit_match_c / sum([len(p) for p in gt_parts])
        dlength = abs(sum(len(p) for p in pred_parts) - sum(len(p) for p in gt_parts))
        return {
            "exact_match": exact_match,
            "digit_match": digit_match,
            "dlength": dlength
        }

if __name__ == "__main__":
    PROJECT_FOLDER = "Num-Value-Model"
    MODEL_VARIANT_TO_TEST = "best_model_numbercookbook_up_to_7_basic"
    FILENAME = f"test_curriculum_{MODEL_VARIANT_TO_TEST}.json"

    dataset = json.load(open(f"{PROJECT_FOLDER}/{FILENAME}", "r"))
    metrics = StringMetrics()
    for task_name in dataset:
        if task_name.endswith("Integer") or task_name.endswith("int"):
            expected_type = "Integer"
        elif task_name.endswith("Float") or task_name.endswith("float"):
            expected_type = "Float"
        elif task_name.endswith("Fraction") or task_name.endswith("fraction"):
            expected_type = "Fraction"
        elif task_name.endswith("ScientificNotation") or task_name.endswith("scientific"):
            expected_type = "ScientificNotation"
        else:
            raise ValueError(f"Invalid task name {task_name}")

        for dig in dataset[task_name]:
            for item in dataset[task_name][dig]:
                if "predicted_solution" not in item:
                    continue
                pred_str = copy.deepcopy(item["predicted_solution"])
                gt_str = copy.deepcopy(item["solution"])
                result = metrics(pred_str, gt_str, expected_type)

                item['result'] = {
                    "exact_match": result["exact_match"],
                    "digit_match": result["digit_match"],
                    "dlength": result["dlength"]
                }


    json.dump(dataset, open(f"{PROJECT_FOLDER}/metrics_{FILENAME}", "w"), indent=4)
