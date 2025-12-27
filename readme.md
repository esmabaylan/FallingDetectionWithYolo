# Fall Detection Project

A simple real-time fall detection system using Python and YOLOv8. Detects falls from webcam or test videos/images.

![demo video](./result/tenor.gifs)

## Project Structure

- labeling/ - Dataset labeling files  
- result/ - Images and videos with detection results  
- TestData/ - Test images and videos  
- datasetpreparing.ipynb - Prepare dataset notebook  
- modelTrain.ipynb - Train the model notebook  
- modelTest.py - Test the model  
- webcam.py - Real-time webcam detection  
- yolov8n.pt - Pretrained YOLOv8 model  
- yolov8.yaml - YOLOv8 config file  

## Dataset

[Fall Detection Dataset on RoboFlow](https://app.roboflow.com/teknofest-dtfxh/fall-detection-acou5-kjoeh)

## Usage
Run webcam detection:  

python webcam.py

Run test on videos/images:

python modelTest.py

## Requirements

* Python 3.8+
* OpenCV
* PyTorch
* YOLOv8 (ultralytics)s

## License

MIT License

