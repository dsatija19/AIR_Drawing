# ✋ Gesture-Based 3D Shape Recognition and Manipulation

A real-time computer vision application that lets users draw 2D shapes in the air using hand gestures and automatically converts them into interactive 3D solid objects. Built with **Python**, **OpenCV**, and **MediaPipe**, the project demonstrates touchless 3D modeling through intuitive gesture recognition.

---

## 🚀 Features

* ✍️ Draw shapes using your index finger
* 🔍 Automatic shape detection (Triangle, Square, Rectangle, Pentagon, Hexagon, Circle, Polygon)
* 🧊 Convert 2D sketches into solid 3D objects
* 🤏 Resize objects using a pinch gesture
* 👍 Move objects using a thumbs-up gesture
* ✋ Rotate the 3D scene with the left hand
* 🖐 Clear the workspace with an open hand
* 🎨 Multiple object colors with depth-based rendering
* ⚡ Real-time hand tracking using MediaPipe

---

## 🛠️ Tech Stack

* Python
* OpenCV
* MediaPipe Tasks API
* NumPy

---

## 📂 Project Structure

```text
├── gesture_3.py          # Main application
├── hand_landmarker.task  # MediaPipe model (downloaded automatically)
├── README.md
```

---

## 📥 Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

Install the required packages:

```bash
pip install opencv-python mediapipe numpy
```

Run the project:

```bash
python gesture_3.py
```

---

## 🎮 Gesture Controls

| Gesture              | Action                           |
| -------------------- | -------------------------------- |
| ☝️ Index Finger      | Draw a shape                     |
| ✊ Fist               | Convert drawing into a 3D object |
| 🤏 Pinch             | Resize nearest object            |
| 👍 Thumbs Up         | Move nearest object              |
| ✋ Left Hand Movement | Rotate the 3D scene              |
| 🖐 Open Hand         | Clear all objects                |

---

## ⚙️ How It Works

1. Detects hand landmarks using MediaPipe.
2. Tracks the index finger to capture freehand drawings.
3. Converts the traced path into a polygon.
4. Classifies the detected shape.
5. Extrudes it into a solid 3D model.
6. Renders the object with perspective projection and depth-based shading.
7. Enables real-time interaction using gesture controls.

---

## 💡 Applications

* Human-Computer Interaction (HCI)
* Gesture-Controlled Interfaces
* Computer Vision
* Touchless CAD Systems
* Educational Demonstrations
* Interactive 3D Modeling

---

## 🔮 Future Improvements

* Export models as OBJ/STL
* AR/VR integration
* Texture mapping and lighting
* Voice command support
* AI-assisted shape refinement

---

## 👨‍💻 Author

**Devansh Satija**

If you found this project helpful, consider giving it a ⭐ on GitHub!
