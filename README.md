GUI STRUCTURE:
- 5 Tabs
	1. spectrometers
    - live display from two spectrometers
    - BG subtraction toggle
    - Calibration files for the two spectrometers if available.
    - in simple words - spectra = (spectra seen by spectrometer)*calibration file spectrum - background 
    - stage - connect, move around to find peak intensities
	3. Measurement (main tab)
		- conducting the measurement, either just display the measurement (dummy run) or run the FROG measurement and save data
		- also saving settings.txt in the same folder with settings used during scan
		- option of dummy fast scan without saving anything
		- live display of live spectra possible
		- live display of progressing spectrogram
	4. Postprocessing
		- includes stitching on the BG-subtracted, calibrated data
		- saving the stitched spectrogram.txt
    - option to observe stitching performance on individual delay positions. Once satisfied, run for all delay position spectra
    - Save the stitched spectrum in a file
	5. FROG retrieval
    - retrieve FROG data
    - option to adjust wavelength range of interest
    - automatically interpolates the data to an n x n square, where n is a power of 2 
	6. Asymmetry (blank for now)
    - might explore this possibility in future, empty for now.
