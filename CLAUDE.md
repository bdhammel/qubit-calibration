## goals

This repo builds a library based on `qiskit` for the purpose of exploring calibration strategies for noisy circuits.

The library wraps standard `qiskit` operators, with noisy perturbations. 
The library defines the operators from the perspective of a physical system. 

## Context

I am learning quantum computing and RL. This is NOT production software, this is a learning project.
I may ask for things that are not ideal for production, claude should support these decisions to help me learn. However, in my ignorance, I may ask for things that don't make sense, or are inappropriate for understanding the problem. In this case claude should clarify and propose alternatives.

The end goal will be a library which allows defining a quantum circuit and querying it in a API that is consistent with OpenAI GYM.

## Instructions

 - Add units to variables as comments e.g. `t # ms`. do this inline or in the docstring for parameters

## Planned Experiments
There will be a list of directories in @./calibration_projects/ for the following experiments. These will contain the quantum circuit and experiments with different calibration strategies 

 - Noisy Rabi oscillator
 - Calibrate Rabi oscillator
 - Bell State creation + state fidelity measurement
 - Deutsch — Elitzur-Vaidman Bomb
 - Deutsch as circuit calibration
