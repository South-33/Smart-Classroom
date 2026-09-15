# Continuity rescue fixtures

This directory holds small, spent detector-output fixtures used to decide
whether learned same-camera continuity rescue should even be reopened.

`session4_camA_yolo26n_conf005.detections.json` is the exact cached detector
stream used to reproduce the Aug-29 duplicate/new-ID failure mechanism. The
current production SFSORT is rerun from these detections. Frames 390-419 must
remain one physical track, while the real two-person overlap at frames 208-219
must remain two tracks. The evidence plan binds the fixture SHA-256.

The fixture is tracker input only. It contains no enrolled identity labels and
is not passage qualification evidence.
