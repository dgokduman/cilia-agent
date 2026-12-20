import importlib.util
from pathlib import Path

from cilia_agent.agent.prompts import clean_task_description

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("viva_demo", ROOT / "scripts" / "viva_demo.py")
viva_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viva_demo)


def test_public_real_train_data_gets_matching_task_text_and_dataset_id():
    dataset_id, task = viva_demo.dataset_settings("/x/datasets/bbbc038/yolo_v1/data.yaml", real_train=True)
    assert dataset_id == "bbbc038_v1"
    assert "nuclei" in task and "cilia" not in task.lower()
    assert clean_task_description(task) == task  # accepted by the same check the campaign config uses
    dataset_id, task = viva_demo.dataset_settings("coco8-seg.yaml", real_train=True)
    assert dataset_id == "coco8_seg" and "cilia" not in task.lower()
    clean_task_description(task)


def test_mock_and_private_data_keep_the_campaign_settings():
    assert viva_demo.dataset_settings("/x/datasets/bbbc038/yolo_v1/data.yaml", real_train=False) is None
    assert viva_demo.dataset_settings("/x/other/data.yaml", real_train=True) is None
    assert viva_demo.dataset_settings(None, real_train=True) is None
