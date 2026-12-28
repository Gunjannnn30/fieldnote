# Detector report

Model: `yolov8n.pt`, 12 epochs at 640 px, CPU.
Trained on 480 generated pictures (962 labelled objects), evaluated on 120 held-out pictures.

| metric | value |
|---|---|
| mAP@0.5 | 0.912 |
| mAP@0.5:0.95 | 0.857 |
| precision | 0.900 |
| recall | 0.824 |

## Per class

| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| data_plate | 0.902 | 0.886 | 0.964 | 0.907 |
| pressure_gauge | 0.915 | 0.895 | 0.976 | 0.926 |
| fault_display | 0.957 | 0.733 | 0.870 | 0.839 |
| pt_chart | 0.805 | 0.870 | 0.898 | 0.849 |
| wiring_diagram | 0.919 | 0.800 | 0.916 | 0.867 |
| spec_table | 0.905 | 0.758 | 0.850 | 0.756 |

## The three corpus photos

| photo | expected | found | confidence | IoU |
|---|---|---|---|---|
| job_photo_nameplate.png | data_plate | yes | 0.94 | 0.96 |
| job_photo_suction_gauge.png | pressure_gauge | yes | 0.85 | 0.70 |
| job_photo_control_board.png | fault_display | yes | 0.34 | 0.91 |

These pictures are rendered by the project's own fixture renderers, so the boxes above are where the renderer drew the object, not a guess.
