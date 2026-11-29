#!/bin/sh
# 프로젝트 전체를 처음부터 다시 만든다.
#
#   sh rebuild_all.sh [표준어문장csv]
#
# 순서가 중요하다. 사전이 바뀌면 블록리스트와 어휘가 바뀌고, 그러면 데이터와 모델을 다시 만들어야 한다.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
REAL=${1:-}
EP=${EPOCHS:-12}

echo "== 1/6  역전파 검증 =="
python3 tests/test_gradients.py

echo "== 2/6  사전 정리 (안전 / 중의적 분리) =="
if [ -n "$REAL" ]; then
  python3 curate_lexicon.py --real_csv "$REAL" --known_slang_csv "$REAL" --apply
else
  echo "   (표준어 csv가 없어 건너뜀)"
fi

echo "== 3/6  병렬 코퍼스 생성 =="
if [ -n "$REAL" ]; then
  python3 build_data.py --real_csv "$REAL"
else
  python3 build_data.py
fi

echo "== 4/6  모델 6종 학습 (2개씩 병렬) =="
mkdir -p results/ckpt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
( for k in seq2seq attention copy;       do python3 train.py --kind $k --epochs $EP > results/ckpt/stdout_$k.txt 2>&1; done ) &
( for k in peeky attention_bi copy_bi;   do python3 train.py --kind $k --epochs $EP > results/ckpt/stdout_$k.txt 2>&1; done ) &
wait
grep -h '^done' results/ckpt/stdout_*.txt

echo "== 5/6  평가 =="
python3 evaluate.py > results/neural_report.txt 2>&1 || true
tail -n 20 results/neural_report.txt
if [ -n "$REAL" ]; then
  python3 evaluate_matcher.py --real_csv "$REAL" | tee results/matcher_report.txt
fi

echo "== 6/6  그림 =="
python3 plot_curves.py
python3 visualize.py --kind copy_bi --text "오운완을 인증합니다ㅋㅋ"
python3 visualize.py --kind attention --text "오운완을 인증합니다ㅋㅋ"

echo
echo "완료. results/ 를 확인하세요."
