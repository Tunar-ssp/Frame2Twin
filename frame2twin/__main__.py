import argparse
import time

from .store import Store


def build(args):
    from . import depth, frames, join, model, place

    store = Store(args.twin)
    steps = [
        ("photos", lambda: frames.pick_frames(args.source, store, fps=args.fps)),
        ("depth", lambda: depth.run(store, model=args.model)),
        ("join", lambda: join.join(store, scale_by=args.scale_by)),
        ("model", lambda: model.build(store, voxel=args.voxel)),
        ("places", lambda: place.learn_places(store)),
    ]
    for name, step in steps:
        start = time.time()
        step()
        print(f"{name}: {time.time() - start:.0f} s")
    print(f"Done. See it with: python -m frame2twin show {args.twin}")


def open_viewer(args):
    from .viewer import Viewer

    viewer = Viewer(Store(args.twin), args.port, "0.0.0.0" if args.share else "127.0.0.1")
    print(f"Open {viewer.start()} in a browser")
    return viewer


def show(args):
    open_viewer(args)
    input("Press Enter to stop\n")


def find(args):
    import cv2

    from .place import Finder

    photo = cv2.imread(args.photo)
    if photo is None:
        raise SystemExit(f"cannot read {args.photo}")
    place = Finder(Store(args.twin)).find(photo)
    if not place.ok:
        print("This photo was not found in the model")
        return
    x, y, z = place.c2w[:3, 3]
    print(f"x {x:.2f}  y {y:.2f}  z {z:.2f} metres")


def follow(args):
    from . import place

    source = int(args.camera) if args.camera.isdigit() else args.camera
    place.follow(Store(args.twin), source, open_viewer(args))


def main():
    parser = argparse.ArgumentParser(prog="frame2twin")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("build", help="make a 3D model from a video or a folder of photos")
    p.add_argument("source")
    p.add_argument("twin", help="folder for the result")
    p.add_argument("--fps", type=float, default=5, help="at most this many photos from one second of video")
    p.add_argument("--voxel", type=float, default=0.01, help="detail of the model in metres")
    p.add_argument("--scale-by", type=float, default=1,
                   help="correct the size: a real length / the same length in the model")
    p.add_argument("--model", default="depth-anything/DA3-LARGE-1.1")
    p.set_defaults(run=build)

    p = commands.add_parser("show", help="open the model in the browser")
    p.set_defaults(run=show)
    q = commands.add_parser("follow", help="show live where the camera is in the model")
    q.add_argument("--camera", default="0", help="webcam number, video file or stream address")
    q.set_defaults(run=follow)
    for command in (p, q):
        command.add_argument("twin")
        command.add_argument("--port", type=int, default=8000)
        command.add_argument("--share", action="store_true", help="other devices in the network can open it")

    p = commands.add_parser("find", help="find where one photo was taken")
    p.add_argument("twin")
    p.add_argument("photo")
    p.set_defaults(run=find)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
