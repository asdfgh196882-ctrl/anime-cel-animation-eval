r"""Assemble the shared folder (OneDrive link) for the final report.
Capstone results exist only as recovered frame sequences, so they are encoded to mp4 here (8fps, the evaluation rate).
Usage: python make_share.py <out_dir>
"""
import csv, glob, os, shutil, sys
import cv2

W = r'D:\thesis_work'
REPORT = r'<보고서 폴더>\03_최종보고서'
out = sys.argv[1]


def cp(src, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in glob.glob(src):
        if os.path.isfile(f):
            shutil.copy2(f, dst_dir)


def cptree(src, dst):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)


def frames_to_mp4(frame_dir, path, fps=8):
    fs = sorted(glob.glob(os.path.join(frame_dir, '*.png')) + glob.glob(os.path.join(frame_dir, '*.jpg')))
    if not fs:
        return 0
    first = cv2.imread(fs[0]); h, w = first.shape[:2]
    w2, h2 = w - w % 2, h - h % 2
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w2, h2))
    for f in fs:
        im = cv2.imread(f)
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h))
        vw.write(im[:h2, :w2])
    vw.release()
    return len(fs)


# 01 code
cp(W + r'\code\*.py', out + r'\01_코드')

# 02 generated videos
cap = out + r'\02_생성영상\1_ComfyUI_상반기'
os.makedirs(cap, exist_ok=True)
names = {'panel0': '입력동작', 'panel1': '1차', 'panel2': '2차'}
for clip in sorted(os.listdir(W + r'\data\capstone')):
    for p, label in names.items():
        d = os.path.join(W, 'data', 'capstone', clip, p)
        if os.path.isdir(d):
            frames_to_mp4(d, os.path.join(cap, f'{clip}_{label}.mp4'))
cp(W + r'\Kling_outputs\*.mp4', out + r'\02_생성영상\2_Kling')
cp(W + r'\pilot\output\*.mp4', out + r'\02_생성영상\3_다중뷰_시범')

# 03 inputs
cp(W + r'\data\concepts\*', out + r'\03_입력\컨셉이미지')
cptree(W + r'\kling_inputs_api', out + r'\03_입력\Kling_입력(규격 맞춤)')
cp(W + r'\pilot\input\*', out + r'\03_입력\다중뷰_시범_동작영상')
cp(W + r'\pilot\views\*', out + r'\03_입력\다중뷰_후보와_선택')
cp(W + r'\pilot\refs\*', out + r'\03_입력\다중뷰_선택된_참조')

# 04 results
r = out + r'\04_평가결과'
cptree(W + r'\results\analysis_all', r + r'\Kling_비교(analysis_all)')
cptree(W + r'\results\analysis_capstone', r + r'\상반기_재평가(analysis_capstone)')
cp(W + r'\results\capstone\summary.csv', r + r'\클립별_요약\capstone')
cp(W + r'\results\kling\summary.csv', r + r'\클립별_요약\kling')
cp(W + r'\results\pilot\*', r + r'\다중뷰_시범')
cp(W + r'\results\pose_validation.json', r + r'\지표검증')
cp(W + r'\results\identity_matrix_*.json', r + r'\지표검증')

# 05 generation logs (uploads.csv is left out: it holds account-linked upload URLs)
g = out + r'\05_생성기록'
os.makedirs(g, exist_ok=True)
shutil.copy2(W + r'\Kling_outputs\generation_log.csv', g + r'\Kling_비교_생성기록.csv')
shutil.copy2(W + r'\pilot\generation_log.csv', g + r'\다중뷰_시범_생성기록.csv')
cp(W + r'\data\manifest_*.csv', g)

# 06 report
cp(REPORT + r'\26-2_<이름>_졸업논문_최종보고서.docx', out + r'\06_보고서')
cp(REPORT + r'\26-2_<이름>_졸업논문_최종보고서.pdf', out + r'\06_보고서')

n, mb = 0, 0
for root, _, files in os.walk(out):
    for f in files:
        n += 1; mb += os.path.getsize(os.path.join(root, f)) / 2**20
print(f'{n} files, {mb:.1f} MB')
