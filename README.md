# REN-03: Cloud Cover Interference & Solar PV Telemetry Analytics

**Author:** Janelle R. Ladica (`TUPM-26-1844`)  
**Program:** Department of Electronics Engineering, Technological University of the Philippines – Manila  

## Overview
A Flask-authenticated engineering data science web application that processes Kaggle Solar Power Plant 1 generation and weather sensor telemetry (`n = 1,733` cleaned daytime observations from inverter `1BY6WEcLGh8j5v7`, 06:00–18:00) to quantify solar irradiance drops, AC power stability, distribution skewness, and sky-regime shifts.

## Setup & Execution
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt