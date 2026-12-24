# Frame2Twin

Frame2Twin makes a 3D model of a room from a normal video, in real metres. After that it can find a camera inside the model: you walk with a phone or a webcam, and it shows live where you are.

![The video on the left, and the place of its camera in the model on the right](docs/demo.gif)

The room in the demo is from the public Stanford Lounge dataset, and its depth comes from the dataset, not from Depth Anything 3.

## How it works

1. **Photos.** It takes the sharpest frames from the video.
2. **Depth.** Depth Anything 3 looks at 20 photos at a time and gives their depth and cameras. A second model gives the real size in metres.
3. **Joining.** Every group has its own space and size. Neighbour groups share 8 photos, so the same pixels show how to put them together. When the camera comes back to an old place, that closes the loop and removes the drift.
4. **Model.** All depth images go into a grid of small cells, and only cells near a surface are kept.
5. **Finding the camera.** It finds the same points in the new photo and in the model, and works out where the camera must be. If it is not sure, it says "not found".

Only one group of photos is in memory at a time, so a long video needs almost the same memory as a short one.

## Run it

You need Python 3.10 to 3.12 and an NVIDIA GPU. The settings are chosen for 8 GB of GPU memory.

```sh
pip install -r requirements.txt
python -m frame2twin build room.mp4 myroom
python -m frame2twin show myroom
python -m frame2twin follow myroom --camera 0
python -m frame2twin find myroom photo.jpg
```

`--camera` can also be a video file or the address of a phone camera stream. If you know a real length in the room, measure it in the viewer and correct the size with `--scale-by`.
