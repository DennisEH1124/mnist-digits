# Handwritten number detection

## The problem
Build an AI model that can recognize handwritten numbers from 0 to 9. This is a classic beginner deep learning project because it shows how image data is processed and how neural networks identify visual patterns. 

Project output: A digit recognition model that predicts handwritten numbers from image input. 
Tools used: Python, TensorFlow, Keras, CNN, NumPy, Matplotlib 
Data source: MNIST handwritten digit dataset 
Core concept: Image classification, convolutional neural networks, model training, and accuracy evaluation 

Idea from: https://skillifysolutions.com/blogs/artificial-intelligence/best-ai-project-ideas-for-students/

## Product hypothesis
Claude code generated solution. 
## Demo
Experimented with raw, high res and low res images.

## My role
Claude code generated solution. Tested self-generated examples. 

## Evaluation and results
Learned that tight cropping is critical for accuracy. Otherwise, fairly accurate. 

## Product decisions and tradeoffs
Seems fairly accurate with no modification (assuming image source is properly cropped). 

## What I would do next
1. Expand solution to maintain accuracy, even when image is not properly cropped.
1. Expand solution beyond single digits.
    1. Characters (e.g. a, b, c)
    1. Multiple numbers (e.g. 11, 217, 384)
    1. Multiple numbers and characters (e.g. 568B, h4x0r) - could be ALPR
    1. Special characters (e.g. @, ., ,) - could be full OCR solution

