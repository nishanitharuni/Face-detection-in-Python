# Face Detection Project

A real-time face detection application using OpenCV with Haar and LBP cascade classifiers. This project demonstrates computer vision techniques for detecting faces, eyes, and smiles in live video streams from a webcam.

## Features

- **Real-time face detection** using webcam
- **Dual classifier support**: Haar and LBP cascade classifiers
- **Additional feature detection**: Eyes and smiles
- **Performance comparison** between Haar and LBP classifiers
- **Snapshot functionality** to save detected faces
- **Live FPS monitoring**
- **Interactive controls** for real-time configuration

## Requirements

- Python 3.7+
- OpenCV
- NumPy
- Webcam

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd face-detection-project
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the main application:
```bash
python face_detector.py
```

### Controls

- **'h'** - Switch to Haar classifier
- **'l'** - Switch to LBP classifier  
- **'e'** - Toggle eye detection on/off
- **'s'** - Toggle smile detection on/off
- **'c'** - Take a snapshot (saved to `snapshots/` folder)
- **'q'** - Quit the application

### Classifier Comparison

**Haar Classifier:**
- More accurate face detection
- Slower processing speed
- Better for high-quality detection

**LBP Classifier:**
- Faster processing speed
- Good accuracy for real-time applications
- More efficient for mobile/embedded systems

## Project Structure

```
face-detection-project/
├── face_detector.py      # Main application
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── .gitignore           # Git ignore rules
└── snapshots/           # Saved snapshots (created automatically)
```

## Features Explained

### Face Detection
The application uses OpenCV's cascade classifiers to detect faces in real-time video streams. Both Haar and LBP classifiers are supported for comparison.

### Additional Features
- **Eye Detection**: Detects eyes within detected face regions
- **Smile Detection**: Identifies smiles in face regions
- **Performance Monitoring**: Shows real-time FPS counter

### Snapshot Functionality
Press 'c' to save the current frame with all detections. Snapshots are saved with timestamps and face count information.

## Technical Details

The application uses OpenCV's `CascadeClassifier` with the following parameters:
- `scaleFactor=1.1`: Image scale reduction factor
- `minNeighbors=5`: Minimum neighbors for detection
- `minSize=(30, 30)`: Minimum face size

## Troubleshooting

**Webcam not working:**
- Ensure your webcam is connected and not being used by another application
- Check camera permissions in your system settings

**Poor detection performance:**
- Ensure good lighting conditions
- Try adjusting the classifier parameters in the code
- Switch between Haar and LBP classifiers to find the best performance

**Installation issues:**
- Make sure you have Python 3.7+ installed
- Use `pip install --upgrade pip` before installing requirements
- On some systems, you may need to install OpenCV with: `pip install opencv-python-headless`

## Contributing

Feel free to contribute to this project by:
- Adding new features
- Improving detection accuracy
- Optimizing performance
- Adding support for more classifiers

## License

This project is open source and available under the MIT License.
