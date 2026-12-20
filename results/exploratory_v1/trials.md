| method | trial | model | imgsz | epochs_requested | epochs_completed | lr0 | aug | mask_P | mask_R | best_epoch | val_mask_map50 | val_mask_map50_95 | gpu_s | status | expected_val_map |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llm_reflection | t00 | yolo11n-seg | 512 | 30 | 30 | 0.001 | light | 0.7827 | 0.7118 | 11 | 0.7357 | 0.2798 | 332.9 | completed | 0.45 |
| llm_reflection | t01 | yolo11s-seg | 512 | 75 | 75 | 0.003 | default | 0.8566 | 0.6886 | 62 | 0.7623 | 0.2951 | 1414 | completed | 0.42 |
| llm_reflection | t02 | yolo11s-seg | 512 | 30 | 30 | 0.003 | heavy | 0.8202 | 0.6747 | 26 | 0.7844 | 0.2861 | 583.1 | completed | 0.34 |
| llm_reflection | t03 | yolo11m-seg | 512 | 75 | 75 | 0.003 | default | 0.847 | 0.7995 | 59 | 0.7948 | 0.3102 | 3429 | completed | 0.35 |
| llm_reflection | t04 | yolo11m-seg | 640 | 50 | 50 | 0.003 | default | 0.9314 | 0.7145 | 50 | 0.8028 | 0.3426 | 3512 | completed | 0.34 |
| llm_reflection | t05 | yolo11n-seg | 512 | 75 | 75 | 0.003 | default | 0.8303 | 0.6967 | 42 | 0.7455 | 0.2957 | 831.3 | completed | 0.355 |
| llm_reflection | t06 | yolo11s-seg | 512 | 30 | 30 | 0.003 | default | 0.8109 | 0.7199 | 27 | 0.7676 | 0.3055 | 560.2 | completed | 0.32 |
| tpe | t00 | yolov8m-seg | 640 | 20 | 20 | 0.01 | light | 0.8178 | 0.6692 | 20 | 0.7483 | 0.3065 | 1097 | completed | - |
| tpe | t01 | yolov8n-seg | 640 | 30 | 30 | 0.01 | default | 0.7824 | 0.6847 | 29 | 0.739 | 0.299 | 445.9 | completed | - |
| tpe | t02 | yolo11s-seg | 640 | 30 | 30 | 0.0003 | heavy | 0.8256 | 0.7318 | 23 | 0.7877 | 0.3509 | 828.8 | completed | - |
| tpe | t03 | yolo11s-seg | 512 | 75 | 75 | 0.001 | heavy | 0.8363 | 0.7368 | 23 | 0.8023 | 0.3122 | 1421 | completed | - |
| tpe | t04 | yolov8m-seg | 512 | 10 | 10 | 0.0003 | default | 0.846 | 0.7569 | 9 | 0.7788 | 0.3208 | 361.1 | completed | - |
| tpe | t05 | yolo11n-seg | 640 | 100 | 100 | 0.001 | heavy | 0.8711 | 0.7419 | 53 | 0.8493 | 0.3645 | 1566 | completed | - |
| tpe | t06 | yolo11n-seg | 640 | 20 | 20 | 0.001 | heavy | 0.8005 | 0.7141 | 14 | 0.8026 | 0.3168 | 320.7 | completed | - |
| tpe | t07 | yolo11m-seg | 640 | 100 | 67 | 0.001 | heavy | 0.8366 | 0.7824 | 44 | 0.8645 | 0.3582 | 4719 | truncated | - |
