# Export a fixed random reference sample and all 44 saved low-IoU test cases.
# No training, inference, threshold changes, or edits to original evidence occur here.
import csv, json, random, hashlib, zipfile, shutil, subprocess, sys
from collections import defaultdict
import cv2
import numpy as np
try:
    from pycocotools import mask as review_coco
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pycocotools'])
    from pycocotools import mask as review_coco

def review_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))
def review_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()
def review_write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

review_seed = 20261130
review_rng = random.Random(review_seed)
review_frames = review_csv(review_m5 / 'data/frame_manifest_afa31e30cdda.csv')
review_selected = []
for split, count in [('train', 30), ('val', 10), ('test', 10)]:
    candidates = [r for r in review_frames if r['split'] == split]
    video_ids = sorted({r['video_id'] for r in candidates})
    for video_id in sorted(review_rng.sample(video_ids, count)):
        choices = sorted([r for r in candidates if r['video_id'] == video_id], key=lambda r: int(r['frame_index']))
        review_selected.append(dict(review_rng.choice(choices)))
review_test = review_csv(review_run / 'evaluation/test/per_frame_t0.05.csv')
review_failures = [r for r in review_test if float(r['foreground_iou']) < 0.5]
assert len(review_selected) == 50 and len(review_failures) == 44
review_lookup = {(r['split'], r['video_id'], int(r['frame_index'])): r for r in review_frames}
review_needed = {(r['split'], r['video_id'], int(r['frame_index'])): r for r in review_selected}
for r in review_failures:
    key = ('test', r['video_id'], int(r['frame_index']))
    review_needed[key] = review_lookup[key]
review_out = Path('/content/m5_feedback_evidence_20261130')
review_out.mkdir(exist_ok=True)
review_write_csv(review_out / 'random_reference_sample.csv', review_selected)
review_write_csv(review_out / 'all_44_low_iou_test_frames.csv', review_failures)
review_zip = Path('/content/pothole_video_feedback.zip')
if not review_zip.exists():
    print('Copying the source archive to CPU storage...', flush=True)
    shutil.copy2(review_project / 'pothole_video.zip', review_zip)
assert review_sha(review_zip) == '34a98a297f2e29c646cbdada37d820d2c8648e2ed5d15a28f72744d365fe9522'
review_videos = defaultdict(list)
for key, row in review_needed.items():
    review_videos[key[:2]].append(row)
review_checks = []
with zipfile.ZipFile(review_zip) as archive:
    for number, ((split, video_id), rows_for_video) in enumerate(sorted(review_videos.items()), 1):
        captures = {}
        for kind in ('rgb', 'mask'):
            local_video = Path('/content') / f'review_{kind}.mp4'
            local_video.write_bytes(archive.read(f'pothole_video/{split}/{kind}/{video_id}.mp4'))
            captures[kind] = cv2.VideoCapture(str(local_video))
        wanted = {int(r['frame_index']): r for r in rows_for_video}
        for frame_index in range(max(wanted) + 1):
            ok_rgb, rgb = captures['rgb'].read()
            ok_mask, mask = captures['mask'].read()
            assert ok_rgb and ok_mask, (split, video_id, frame_index)
            if frame_index not in wanted:
                continue
            row = wanted[frame_index]
            rgb = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA)
            reference = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) > 127
            reference = cv2.resize(reference.astype(np.uint8), (640, 640), interpolation=cv2.INTER_NEAREST) * 255
            checks = {'split': split, 'video_id': video_id, 'frame_index': frame_index}
            for field, array in [('image', rgb), ('mask', reference)]:
                destination = review_out / row[f'{field}_path']
                destination.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(destination), array)
                checks[field + '_sha_matches_original'] = review_sha(destination) == row[field + '_sha256']
            assert checks['mask_sha_matches_original'], f'Reference fingerprint differs: {checks}'
            review_checks.append(checks)
        for capture in captures.values():
            capture.release()
        if number == 1 or number % 10 == 0 or number == len(review_videos):
            print(f'Restored videos: {number}/{len(review_videos)}', flush=True)

review_pred_dir = review_out / 'predictions'
review_pred_dir.mkdir(exist_ok=True)
for row in review_failures:
    name = f"{row['video_id']}_f{int(row['frame_index']):02d}"
    cache_path = review_run / 'evaluation/test/frame_predictions' / (name + '.json')
    cached = json.loads(cache_path.read_text())
    union = np.zeros((640, 640), dtype=bool)
    for instance in cached['instances']:
        if float(instance['score']) >= 0.05:
            rle = instance['segmentation']
            union |= review_coco.decode({'size': rle['size'], 'counts': rle['counts'].encode('ascii')}).astype(bool)
    reference = cv2.imread(str(review_out / row['mask_path']), cv2.IMREAD_GRAYSCALE) > 127
    counts = {'tp': int(np.sum(reference & union)), 'fp': int(np.sum(~reference & union)), 'fn': int(np.sum(reference & ~union))}
    assert all(counts[k] == int(row[k]) for k in counts), (name, counts)
    assert cv2.imwrite(str(review_pred_dir / (name + '.png')), union.astype(np.uint8) * 255)
    shutil.copy2(cache_path, review_pred_dir / (name + '.json'))
review_write_csv(review_out / 'restoration_checks.csv', review_checks)
review_metadata = {'seed': review_seed, 'reference_sample': 50, 'sample_design': '30 train, 10 validation, 10 test videos selected without replacement; one random protocol frame per video; selection independent of performance', 'failure_frames': 44, 'failure_rule': 'All saved test frames with foreground IoU < 0.5', 'confidence': 0.05, 'nms_iou': 0.7, 'resolution': [640, 640], 'new_inference': False, 'source_archive_sha256': review_sha(review_zip), 'cached_predictions_verified_against_saved_tp_fp_fn': 44, 'opencv_version': cv2.__version__, 'image_fingerprint_matches': sum(r['image_sha_matches_original'] for r in review_checks), 'mask_fingerprint_matches': sum(r['mask_sha_matches_original'] for r in review_checks), 'unique_frames': len(review_checks)}
(review_out / 'evidence_metadata.json').write_text(json.dumps(review_metadata, indent=2))
review_bundle = Path(shutil.make_archive(str(review_out), 'zip', review_out))
review_drive_out = review_m5 / 'reports/feedback_review_20261130'
review_drive_out.mkdir(parents=True, exist_ok=True)
shutil.copy2(review_bundle, review_drive_out / review_bundle.name)
print(json.dumps(review_metadata, indent=2), flush=True)
print('Evidence saved:', review_drive_out / review_bundle.name, flush=True)
from google.colab import files
files.download(str(review_bundle))
