"""EP.006 Fusion: PHANTOM's selected-speaker stream feeding ECHO, with KINETIC-style gesture selection.

Modules
  attention   the one place that decides who is selected (mouse, gesture, keyboard all go through it)
  segmenter   voice-activity utterances on the *extracted* stream, tagged with the selection epoch
  echo_client loopback HTTP client for ECHO's PHANTOM bridge (http://127.0.0.1:8765)
  gestures    hand-landmark gesture selection (pointing dwell, open palm), pure logic + a worker
  enroll      optional, in-memory voice references recorded with consent (never written to disk)
  session     FusionSession: wires the live engine and the parts above to the /ws/fusion connection
"""
