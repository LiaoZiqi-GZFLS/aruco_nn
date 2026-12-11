# aruco_nn (standalone build)

Standalone build of the `cv::aruco_nn` neural ArUco pipeline contributed to
opencv_contrib as `modules/aruco_nn` (see the submission issue/PR links below).
Only the main OpenCV 5.x modules are required (core, geometry, imgproc,
objdetect, dnn).

> MIRROR: this repository is generated from the opencv_contrib module sources
> (`tools/mirror_aruco_nn.py` in the development workspace). Do not send feature
> PRs here; upstream changes happen in opencv_contrib.

## Models

| File | Size | MD5 |
|---|---:|---|
| `aruco_yunet_w32.onnx` | 122,747 B | `9fcf873a37294a4feafeb8d1fbb8c10e` |
| `aruco_corner_hm_int8.onnx` | 656,965 B | `eb31c3e29ee8873d3d17218c3200f846` |
| `aruco_decoder_md64.onnx` | 1,040,106 B | `dfa0223ee9abfdb3514171cc23c51280` |

Download them from
https://github.com/LiaoZiqi-GZFLS/aruco_nn_models (commit `f6ff8cf2df325ac745a86694742f6116a0b50bf2`).

## Build and self-check

```bash
cmake -S . -B build -DOpenCV_DIR=<opencv-5.x-build-or-install>
cmake --build build -j
./build/aruco_nn_selfcheck --models <dir-with-the-three-onnx>
./build/detect_aruco_yn --detector-model ... --corner-model ... --decoder-model ... --image frame.jpg
```

The self-check mirrors the upstream accuracy tests (8 checks) and skips when the
models are absent. With a shared OpenCV build, put the OpenCV `bin` directory on
`PATH` (or on `PATH`/next to the executable) so the DLLs resolve.

## Measured (module, classicRefine on, 8 threads, `cv::dnn` CPU)

| Set | Hit | Extra/img | p50 |
|---|---:|---:|---:|
| Liu4K | 0.829 | 0.15 | 54.2 ms |
| G+ArUco held-out | 1.000 | 0.00 | 24.9 ms |
| FlyingArUco v2 test | 0.948 | 0.01 | 21.7 ms |

## License

Apache-2.0 (see LICENSE). Weights were trained in part on the FlyingArUco v2
dataset (CC-BY-4.0, DOI 10.5281/zenodo.14053985); retain the attribution.
