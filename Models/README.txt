Face model for Unveil's blur check (optional)
=============================================

Put ONE of these OpenCV files in this folder, then restart Unveil and run
"Check for blur" again:

  face_detection_yunet_2023mar.onnx   (preferred - better on side views, small faces)
      https://github.com/opencv/opencv_zoo  -> models/face_detection_yunet/

  haarcascade_frontalface_default.xml (older, frontal faces only)
      https://github.com/opencv/opencv     -> data/haarcascades/

With a face model, Unveil flags photos where the scene is sharp but the
person's face is not ("Focus missed face"). Bursts, spot check and training
work without it. Settings > Blur check shows whether a model was found.
