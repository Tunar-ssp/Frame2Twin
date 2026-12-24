# Frame2Twin

A drone knows where it is outside, because of GPS. Inside a building it doesn't. I started Frame2Twin for that: you film a place once with a normal camera, the video becomes a 3D map in metres, and after that a new photo is enough to say where the camera is.

It is not only for drones, a robot or a phone has the same problem.

![A camera moves through a lounge. Its place in the 3D model is found from each photo](docs/images/walk.gif)

On the left is what the camera sees. The orange camera on the right is where the program thinks it is, and it only gets the photo. None of these photos were used to build the map.

**[Open the project page](https://tunar-ssp.github.io/Frame2Twin/)** to turn the room yourself, put the pieces together with a slider and see what went wrong on the way.

## How it works

A neural network, [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), gives the depth of every photo. Many of the best networks for this compare every photo with every other one, which is N², so [long videos get too slow or too big](https://arxiv.org/abs/2509.02560). Linear networks read the photos one by one, but on a long video [they start to forget](https://arxiv.org/abs/2509.26645).

I went between the two and give it 20 photos at a time, like [VGGT-Long](https://arxiv.org/abs/2507.16443) does. The work grows with the length of the video and not with its square. The price is that the room arrives in many pieces, and every piece has its own direction and size.

![32 pieces of a room are joined and then processed into one surface](docs/images/pieces.gif)

First the pieces are joined. Then all photos are processed into one surface, here from left to right.

1. **Photos.** It takes sharp frames from the video, and only when the camera has moved enough.
2. **Depth.** 20 photos at a time. A second network guesses the real size in metres.
3. **Joining.** Neighbour pieces share 8 photos, so the same pixels show how they fit. When the camera comes back to an old place, all pieces are moved a little until everything agrees. A piece that does not fit is left out.
4. **Model.** The room is cut into 1 cm cubes, and every photo votes where the surface is. The cubes are kept on the disk, so a longer video does not need more memory.
5. **Finding the camera.** It looks for small details from the map in the new photo. If they fit one place, that is the answer. If not, it says "not found".

## Results

Measured in a public test room where the true place of every photo is known, on 2 CPU cores.

| | |
|---|---|
| New photos found, close to the map | 503 of 503 |
| Typical error of the position | 1.5 cm |
| Time for one photo | 76 ms |
| New photos found, far from the map | 21 of 115 |
| Answers that were more than 30 cm wrong | 0 |
| Memory for 300 photos / 1500 photos | 1.0 GB / 0.8 GB |

The depth in this test is from a sensor with noise added, not from the network. So these numbers show how good the joining and the finding are, and not how good the whole thing is on a phone video.

## One line that broke everything

The network says how to go from the world to the camera. My first versions read it as from the camera to the world. These are the same 78 photos with the same depth:

![The same photos: an explosion of pieces, and a room](docs/images/matrix.png)

## Problems

- **My own phone videos do not work well yet.** With the real network the pieces of a small room often do not agree, and in my last try 15 joins failed and there was no model. This is the next thing to fix.
- The size in metres is a guess. If you know one real length, correct it with `--scale-by`.
- White walls have no details, so it can't find itself there.
- If somebody moves the furniture, the map does not know.
- It has never been on a real drone.

## Run it

You need Python 3.10 to 3.12 and an NVIDIA GPU. The settings are chosen for 8 GB of GPU memory.

```sh
git clone https://github.com/Tunar-ssp/Frame2Twin.git
cd Frame2Twin
pip install -r requirements.txt

python -m frame2twin build room.mp4 myroom
python -m frame2twin show myroom
```

`show` opens the model in the browser, where you can also measure distances. To see live where a webcam is, or to find one photo:

```sh
python -m frame2twin follow myroom --camera 0
python -m frame2twin find myroom photo.jpg
```

Move sideways while you film and finish where you started. Turning around in one place does not show depth.

## Credits

The test room is from Zhou and Koltun, *Dense Scene Reconstruction with Points of Interest*, SIGGRAPH 2013. The large model of Depth Anything 3 is only for non-commercial use.
