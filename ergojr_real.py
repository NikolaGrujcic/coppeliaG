#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Passive-base grip-and-turn on a real Poppy Ergo Jr (pypot / poppy-ergo-jr).

The robot stands on a free bearing. It grips a fixed post with its gripper,
then turns motor m1 by 90 degrees; since the post cannot move, the robot's
base spins 90 degrees on the bearing instead.

Poses come from the CoppeliaSim run (export_trajectory.py), converted to
pypot angles. The sim's closed-loop contact sensing has no equivalent on the
real robot, so here:
  * the arm lowers to the grip pose first, then you slide the post in against
    the fixed jaw (this replaces the sim's "seat" step) and fix it down;
  * grip contact is detected by the gripper motor stalling.

During the turn the camera on the base turns with it: the robot stops every
--photo-step degrees, takes a photo, and stitches the photos into a panorama
(OpenCV, matching features between photos).

Run on the robot's Raspberry Pi, after stopping the robot's API in the Poppy
web interface (it holds the motor serial port):
    python ergojr_real.py              # full run, pauses for you to place the post
    python ergojr_real.py --step       # pause before every phase
    python ergojr_real.py --photo-step 0          # no photos
    python ergojr_real.py --stitch panorama_XXXX  # only stitch saved photos (also works on a PC)
Ctrl+C stops the motion and holds the current pose.
"""
from __future__ import print_function, division

import argparse
import glob
import math
import os
import sys
import time

try:
    input = raw_input  # Python 2 (older Poppy images)
except NameError:
    pass

# --- Poses from the simulation, pypot degrees ---------------------------------
# Arm just above the post (1.4 cm above its top, tool tilted 70 deg from vertical).
APPROACH = {'m1': -137.2, 'm2': -13.2, 'm3': 14.2, 'm4': 42.5, 'm5': 19.3}
# Arm lowered onto the post with the fixed jaw against it (start of "close" in the sim).
GRIP = {'m1': -127.0, 'm2': -24.0, 'm3': 37.0, 'm4': 50.2, 'm5': 11.9}
GRIPPER_OPEN = 0.0
GRIPPER_LIMIT = -30.0   # never close further than this (sim contact happened at -18.7)
SIM_CONTACT = -18.7
ARM = ['m1', 'm2', 'm3', 'm4', 'm5']
M1_LIMIT = 148.0        # XL-320 range is +/-150


def ask(msg, enabled=True):
    if enabled:
        input('\n>>> ' + msg + '  [Enter to continue, Ctrl+C to abort] ')


def goto(robot, pose, duration):
    for name, pos in pose.items():
        getattr(robot, name).goto_position(pos, duration, wait=False)
    time.sleep(duration + .2)


def report(robot, label):
    print('%-14s %s' % (label, '  '.join('%s=%7.1f' % (m.name, m.present_position)
                                        for m in sorted(robot.motors, key=lambda m: m.name))))


def close_gripper(robot, speed, torque, stall_deg):
    """Close m6 gradually; stop when it lags its goal (jaws pressing the post)."""
    m6 = robot.m6
    m6.torque_limit = torque
    goal = m6.present_position
    stalled_since = None
    dt = .03
    while True:
        goal = max(GRIPPER_LIMIT, goal - speed * dt)
        m6.goal_position = goal
        time.sleep(dt)
        lag = m6.present_position - goal   # positive when the jaw is blocked
        if lag > stall_deg:
            stalled_since = stalled_since or time.time()
            if time.time() - stalled_since > .3:
                contact = m6.present_position
                # Keep squeezing a little past the contact point; torque_limit caps the force.
                m6.goal_position = max(GRIPPER_LIMIT, contact - 2 * stall_deg)
                return contact
        else:
            stalled_since = None
        if goal <= GRIPPER_LIMIT and abs(lag) < 1.5:
            return None   # closed fully without meeting anything


def turn(robot, delta, duration, grip_contact, photo_step=0, shoot=None):
    """Turn m1 by delta degrees with smooth (cosine) moves, watching the grip.

    With photo_step, the turn is split into stops every photo_step degrees and
    shoot() is called at the start and at every stop, with the robot still.
    """
    m1, m6 = robot.m1, robot.m6
    start = m1.present_position
    end = start + delta
    if abs(end) > M1_LIMIT:
        raise RuntimeError('m1 would need %.1f deg, beyond the motor range; use --direction %s'
                           % (end, 'ccw' if delta > 0 else 'cw'))
    stops = int(math.ceil(abs(delta) / photo_step)) if shoot and photo_step > 0 else 1
    if shoot:
        shoot(0.)
    dt = .02
    for k in range(stops):
        a, b = start + delta * k / stops, start + delta * (k + 1) / stops
        t0 = time.time()
        while True:
            p = min(1., (time.time() - t0) / (duration / stops))
            m1.goal_position = a + (b - a) * (.5 - .5 * math.cos(math.pi * p))
            if m6.present_position < grip_contact - 6:
                raise RuntimeError('gripper closed further than at contact: the post slipped out')
            if p >= 1:
                break
            time.sleep(dt)
        if shoot:
            time.sleep(.6)   # let the base stop swinging and the camera catch up
            shoot(m1.present_position - start)
    time.sleep(.5)
    return m1.present_position - start


class Camera(object):
    """The base camera, read with OpenCV. The robot is started with camera='dummy',
    so pypot does not hold the camera and a camera problem cannot stop the robot starting."""
    def __init__(self, index):
        import cv2
        self.capture = cv2.VideoCapture(index)
        ok = self.capture.isOpened() and self.capture.read()[0]
        if not ok:
            self.capture.release()
            raise RuntimeError(
                'cannot open camera %d. Check that the camera cable is seated, that the camera is '
                'enabled (sudo raspi-config, then reboot), and that no other program uses it: '
                'stop the robot API in the Poppy web interface and restart the notebook kernel. '
                'Or run without photos: --photo-step 0' % index)

    def frame(self):
        for _ in range(4):   # drop frames buffered while the robot was moving
            self.capture.grab()
        ok, img = self.capture.read()
        if not ok:
            raise RuntimeError('camera returned no image')
        return img

    def close(self):
        self.capture.release()


def stitch(folder):
    """Stitch folder/shot_*.jpg into folder/panorama.jpg. Returns the path or None."""
    import cv2
    files = sorted(glob.glob(os.path.join(folder, 'shot_*.jpg')))
    images = [cv2.imread(f) for f in files]
    if len(images) < 2:
        print('Need at least 2 photos in %s, found %d' % (folder, len(images)))
        return None
    print('Stitching %d photos (this can take a minute on a Raspberry Pi)...' % len(images))
    if hasattr(cv2, 'Stitcher_create'):
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)   # OpenCV 3.4+ / 4
    else:
        stitcher = cv2.createStitcher(False)                     # OpenCV 3.0-3.3
    status, pano = stitcher.stitch(images)
    if status != 0:
        reasons = {1: 'not enough matching detail between photos (try a smaller --photo-step '
                      'or a scene with more texture)',
                   2: 'could not line the photos up', 3: 'could not estimate the camera'}
        print('Stitching failed: %s' % reasons.get(status, 'error %d' % status))
        return None
    out = os.path.join(folder, 'panorama.jpg')
    cv2.imwrite(out, pano)
    print('Panorama saved: %s (%dx%d)' % (out, pano.shape[1], pano.shape[0]))
    return out


def in_notebook_cell():
    """True when this code was pasted into a Jupyter cell (sys.argv is then the kernel's)."""
    # .../ipykernel_launcher.py, or .../ipykernel/__main__.py on older Jupyter installs
    return 'ipykernel' in (sys.argv[0] if sys.argv else '')


def main(argv=None):
    """Run with command line options, or e.g. main(['--step']) from a notebook."""
    if argv is None and in_notebook_cell():
        argv = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--step', action='store_true', help='pause before every phase')
    ap.add_argument('--direction', choices=['ccw', 'cw'], default='ccw',
                    help='m1 turn direction. ccw (+90) stays within the XL-320 range; '
                         'cw (-90) is what the simulation did and only works with a different post placement')
    ap.add_argument('--angle', type=float, default=90., help='m1 turn in degrees')
    ap.add_argument('--turn-time', type=float, default=6., help='seconds for the turn')
    ap.add_argument('--grip-torque', type=float, default=50., help='m6 torque limit, %% (default 50)')
    ap.add_argument('--turn-torque', type=float, default=70., help='m1 torque limit during the turn, %%')
    ap.add_argument('--stall', type=float, default=4., help='m6 lag in degrees that counts as contact')
    ap.add_argument('--no-release', action='store_true', help='keep holding the post at the end')
    ap.add_argument('--photo-step', type=float, default=10.,
                    help='take a photo every this many degrees of the turn; 0 = no photos (default 10)')
    ap.add_argument('--photos-dir', default='.', help='where to create the panorama_<time> folder')
    ap.add_argument('--no-stitch', action='store_true', help='only save the photos')
    ap.add_argument('--stitch', metavar='FOLDER', help='only stitch photos saved earlier, no robot')
    ap.add_argument('--camera', type=int, default=0, help='OpenCV camera index (default 0 = /dev/video0)')
    args = ap.parse_args(argv)

    if args.stitch:
        return 0 if stitch(args.stitch) else 1

    # Check the camera before anything moves, not after the post is gripped.
    camera = None
    if args.photo_step > 0:
        try:
            camera = Camera(args.camera)
        except RuntimeError as e:
            print('Stopped before moving: %s' % e)
            return 1

    from poppy_ergo_jr import PoppyErgoJr   # imported here so --help works off-robot
    try:
        robot = PoppyErgoJr(camera='dummy')
    except Exception as e:
        if camera:
            camera.close()
        print('\nCould not connect to the motors: %s\n'
              'Another program is using the motor serial port. Stop the robot API in the Poppy '
              'web interface. In Jupyter, also restart the kernel if a cell created a robot '
              'earlier (Kernel > Restart), then run again.' % e)
        return 1
    try:
        for m in robot.motors:
            m.compliant = False
            m.torque_limit = 60
        report(robot, 'start')

        ask('Move to the upright pose, then swing m1 toward the post.', args.step)
        goto(robot, dict((n, 0.) for n in ARM + ['m6']), 2.5)
        goto(robot, {'m1': APPROACH['m1']}, 3.)
        ask('Move the arm to the approach pose above the post position.', args.step)
        goto(robot, dict(APPROACH, m6=GRIPPER_OPEN), 3.)
        report(robot, 'approach')

        ask('Lower the arm to the grip pose (no post in place yet).', args.step)
        goto(robot, GRIP, 2.5)
        report(robot, 'lowered')
        ask('Slide the 10 cm post (2 x 1.2 cm section) between the open jaws until it touches '
            'the FIXED jaw, with its top level with the top of the jaws. Do not touch the arm. '
            'Fix the post firmly to the table. In the sim it stood 3 cm from the base plate.')

        ask('Close the gripper.', args.step)
        contact = close_gripper(robot, speed=15., torque=args.grip_torque, stall_deg=args.stall)
        if contact is None:
            raise RuntimeError('gripper closed fully without touching the post: adjust the post and rerun')
        print('Grip contact at m6 = %.1f deg (simulation: %.1f)' % (contact, SIM_CONTACT))
        report(robot, 'gripped')

        delta = args.angle if args.direction == 'ccw' else -args.angle
        ask('Turn m1 by %+.0f deg. The base should spin the other way on its bearing.' % delta, args.step)
        robot.m1.torque_limit = args.turn_torque
        shoot, folder = None, None
        if camera:
            import cv2
            folder = os.path.join(args.photos_dir, time.strftime('panorama_%Y%m%d_%H%M%S'))
            os.makedirs(folder)
            shots = []

            def shoot(turned_deg):
                path = os.path.join(folder, 'shot_%02d.jpg' % len(shots))
                cv2.imwrite(path, camera.frame())
                shots.append(path)
                print('  photo %d at m1 %+.1f deg' % (len(shots), turned_deg))
        turned = turn(robot, delta, args.turn_time, contact, args.photo_step, shoot)
        if shoot:
            print('Saved %d photos in %s' % (len(shots), folder))
        report(robot, 'turned')
        print('m1 turned %.1f deg (asked %+.0f). Measure the base rotation on the bearing to compare.'
              % (turned, delta))

        if not args.no_release:
            ask('Release the post and lift.', args.step)
            robot.m6.goto_position(GRIPPER_OPEN, 1.5, wait=True)
            lift = dict((n, APPROACH[n]) for n in ARM if n != 'm1')
            goto(robot, lift, 2.)
            goto(robot, dict((n, 0.) for n in ARM if n != 'm1'), 2.5)
            report(robot, 'end')
        if folder and not args.no_stitch:
            if not stitch(folder):
                print('The photos are kept. Retry later, on the Pi or a PC with OpenCV:'
                      '  python ergojr_real.py --stitch %s' % folder)
        print('Done.')
        return 0
    except KeyboardInterrupt:
        print('\nAborted: holding the current pose.')
        return 1
    except RuntimeError as e:
        print('\nStopped: %s. Holding the current pose.' % e)
        return 1
    finally:
        for m in robot.motors:
            m.goal_position = m.present_position
        time.sleep(.2)
        robot.close()
        if camera:
            camera.close()


if __name__ == '__main__':
    if in_notebook_cell():
        main()   # sys.exit() would only print a SystemExit traceback in a notebook
    else:
        sys.exit(main())
