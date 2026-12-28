# Detector report

Model: `yolov8n.pt`, 12 epochs at 640 px, CPU.
Trained on 480 generated pictures (962 labelled objects), evaluated on 120 held-out pictures.

| metric | value |
|---|---|
| mAP@0.5 | 0.910 |
| mAP@0.5:0.95 | 0.854 |
| precision | 0.901 |
| recall | 0.827 |

## Per class

| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| data_plate | 0.939 | 0.873 | 0.962 | 0.920 |
| pressure_gauge | 0.859 | 0.921 | 0.932 | 0.900 |
| fault_display | 0.957 | 0.744 | 0.869 | 0.820 |
| pt_chart | 0.818 | 0.826 | 0.857 | 0.816 |
| wiring_diagram | 0.939 | 0.800 | 0.945 | 0.879 |
| spec_table | 0.893 | 0.800 | 0.893 | 0.788 |

## The three corpus photos

| photo | expected | found | confidence | IoU |
|---|---|---|---|---|
| job_photo_nameplate.png | data_plate | yes | 0.96 | 0.96 |
| job_photo_suction_gauge.png | pressure_gauge | yes | 0.65 | 0.68 |
| job_photo_control_board.png | fault_display | no | 0.00 | 0.00 |

These pictures are rendered by the project's own fixture renderers, so the boxes above are where the renderer drew the object, not a guess.
