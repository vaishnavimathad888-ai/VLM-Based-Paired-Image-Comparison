# VLM-Based Paired Image Comparison for Image Sharpness Assessment

## 1. Project Overview

This project focuses on **Computer Vision and Vision-Language Models (VLMs)** for paired image comparison and automated image sharpness assessment.

It uses **OpenCLIP (Contrastive Language-Image Pre-training)** to extract visual representations from images and compare image pairs using similarity measurements.

The main objective is to identify which image in a pair appears sharper and evaluate the consistency of image comparison results through statistical analysis.

## 2. Objectives

- Develop a Vision-Language Model-based approach for paired image comparison.
- Extract visual features from images using OpenCLIP.
- Compare image representations using cosine similarity.
- Identify relatively sharper images from image pairs.
- Analyze comparison consistency using frequency matrices.
- Evaluate results using Chi-Square and Just Noticeable Difference (JND) analysis.

## 3. Technologies and Tools Used

- **Programming Language:** Python
- **Domain:** Computer Vision
- **Model:** OpenCLIP
- **Approach:** Vision-Language Models (VLM)
- **Concepts:** Deep Learning and Image Processing
- **Similarity Measurement:** Cosine Similarity
- **Statistical Analysis:** Frequency Matrix and Chi-Square Test
- **Perceptual Analysis:** Just Noticeable Difference (JND)
- **Data Analysis:** CSV-based experimental results

## 4. Methodology

1. **Image Input:** Provide pairs of images for comparison.
2. **Feature Extraction:** Use OpenCLIP to extract visual representations of the input images.
3. **Similarity Calculation:** Calculate similarity scores using cosine similarity.
4. **Paired Image Comparison:** Compare the image representations to assess relative sharpness.
5. **Frequency Analysis:** Generate frequency matrices to study repeated comparison outcomes.
6. **Statistical Evaluation:** Use Chi-Square analysis to evaluate consistency in comparison results.
7. **JND Analysis:** Study perceptual differences between images using Just Noticeable Difference analysis.

## 5. Project Workflow

Image Input  
↓  
OpenCLIP Feature Extraction  
↓  
Image Representation  
↓  
Cosine Similarity Calculation  
↓  
Paired Image Comparison  
↓  
Sharpness Assessment  
↓  
Frequency Matrix, Chi-Square and JND Analysis  
↓  
Result Evaluation

## 6. Project Results

The repository contains experimental results and analysis files, including:

- Image comparison datasets.
- Pairwise frequency matrices.
- Detailed comparison results.
- Chi-Square analysis results.
- JND analysis results.
- CSV files and result visualizations.

These results help evaluate image comparison patterns and the consistency of sharpness assessments.

## 7. Repository Contents

- `clip_compare.py` – Python source code for CLIP-based image comparison.
- CSV files – Experimental datasets, frequency matrices and statistical analysis results.
- PNG files – Result visualizations.

## 8. Applications

- Image quality assessment.
- Image sharpness comparison.
- Computer Vision applications.
- Vision-Language Model research.
- Perceptual image quality evaluation.
- Automated image comparison systems.

## 9. Acknowledgement

This project was developed as an academic project. Credit is given to the original project contributors and the open-source technologies used.

## 10. Conclusion

This project demonstrates the use of Computer Vision and Vision-Language Models for paired image comparison and relative sharpness assessment. OpenCLIP-based visual representations and similarity measurements are used along with statistical and perceptual analysis techniques to evaluate image comparison results.
