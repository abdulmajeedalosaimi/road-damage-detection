# Prepare the saved M5 evidence for the requested feedback review.
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
review_projects = [p for p in Path('/content/drive/MyDrive').iterdir() if p.is_dir() and p.name.strip() == 'AI Project']
assert len(review_projects) == 1, 'Expected one AI Project folder.'
review_project = review_projects[0]
review_m5 = review_project / 'M5_Segmentation'
review_run = review_m5 / 'runs/m5_yolo11n_seg_v1'
print('Project:', review_project)
print('Saved test predictions:', len(list((review_run / 'evaluation/test/frame_predictions').glob('*.json'))))
print('Frame manifests:', [p.name for p in (review_m5 / 'data').glob('frame_manifest*.csv')])
print('Archive available:', (review_project / 'pothole_video.zip').is_file())
