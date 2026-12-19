# GroundingVLN RTAB-Map RGB-D sidecar

This headless C++ service keeps RTAB-Map's native dependencies outside each
Habitat Python worker. Each TCP client owns an independent `OdometryF2M`
session. RGB is sent as JPEG and aligned metric depth as lossless 16-bit
millimetre PNG. The service returns the continuous local odometry pose, never a
loop-closure-corrected graph pose.

Required development packages are RTAB-Map core/utilite, OpenCV, PCL,
`nlohmann-json`, and pthreads. Build against an installed RTAB-Map prefix.

```bash
cmake -S native/rtabmap_rgbd_server \
  -B /tmp/groundingvln-rtabmap-server \
  -DCMAKE_PREFIX_PATH=/path/to/rtabmap/install
cmake --build /tmp/groundingvln-rtabmap-server -j
```

For a relocated installation without CMake package metadata, supply the include
directories and shared libraries explicitly. Adapt the versioned include paths
and library filenames to the installation. The include root must also provide
the Boost and nlohmann-json headers.

```bash
export INC=/path/to/include
export LIB=/path/to/lib
cmake -S native/rtabmap_rgbd_server -B build/rtabmap -DCMAKE_BUILD_TYPE=Release \
  -DRGBD_INCLUDE_DIRS="$INC;$INC/rtabmap-0.23;$INC/eigen3;$INC/opencv4;$INC/pcl-1.14" \
  -DRGBD_LIBRARIES="$LIB/librtabmap_core.so;$LIB/librtabmap_utilite.so;$LIB/libpcl_common.so;$LIB/libopencv_imgcodecs.so;$LIB/libopencv_core.so"
cmake --build build/rtabmap --parallel
```

The evaluation entry point starts and stops the service automatically when
given `--rtabmap-bin`. To manage it separately, run the command below and pass
`--rtabmap-endpoint 127.0.0.1:18993` to the evaluator. Stop it with Ctrl+C.

```bash
LD_LIBRARY_PATH=/path/to/rtabmap/install/lib \
  /tmp/groundingvln-rtabmap-server/rtabmap_rgbd_server \
    --bind 127.0.0.1 --port 18993 --max-sessions 256
```

The protocol binds to loopback by default and has no authentication.
Keep the port private. `reset` creates or replaces a session, `frame`
requires monotonically increasing indices, and `close` releases it. The server
forces 6DoF, disables motion guesses and hidden odometry resets, and never
receives simulator/robot ground-truth pose. With `Reg/Strategy=1` or `2`, it
constructs the required ICP scan explicitly from the registered depth image.
