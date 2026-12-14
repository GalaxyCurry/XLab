












bool tomographicModels::BlurFilter(float* f, int N_1, int N_2, int N_3, float FWHM, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (params.whichGPU < 0)
	{
		printf("Error: this function is currently only implemented for GPU processing!\n");
		return false;
	}
	float numVol = 1.0;
	if (data_on_cpu)
		numVol = 2.0;
	else
		numVol = 1.0;

	uint64 numElements = uint64(N_1) * uint64(N_2) * uint64(N_3);
	double dataSize = 4.0 * double(numElements) / pow(2.0, 30.0);
	//uint64 maxElements = 2147483646;

	if (getAvailableGPUmemory(params.whichGPU) < numVol * dataSize /*|| numElements > maxElements*/)
	{
		if (data_on_cpu == false || FWHM > 2.0)
		{
			printf("Error: Insufficient GPU memory for this operation!\n");
			return false;
		}
		else
		{
			float* f_out = f;
			float* f_in = (float*)malloc(sizeof(float) * numElements);
			equal_cpu(f_in, f_out, N_1, N_2, N_3);

			// do chunking
			int numSlices = std::min(N_1, maxSlicesForChunking);
			while (getAvailableGPUmemory(params.whichGPU) < numVol * double(numSlices) / double(N_1) * dataSize)
			{
				numSlices = numSlices / 2;
				if (numSlices < 1)
				{
					numSlices = 1;
					break;
				}
			}
			int numChunks = int(ceil(float(N_1) / float(numSlices)));

			//printf("number of slices per chunk: %d\n", numSlices);

			omp_set_num_threads(std::min(int(params.whichGPUs.size()), omp_get_num_procs()));
			#pragma omp parallel for schedule(dynamic)
			for (int ichunk = 0; ichunk < numChunks; ichunk++)
			{
				int sliceStart = ichunk * numSlices;
				int sliceEnd = std::min(N_1 - 1, sliceStart + numSlices - 1);

				int sliceStart_pad = std::max(0, sliceStart - 1);
				int sliceEnd_pad = std::min(N_1 - 1, sliceEnd + 1);
				int numSlices_pad = sliceEnd_pad - sliceStart_pad + 1;

				int sliceStart_relative = sliceStart - sliceStart_pad;
				int sliceEnd_relative = sliceStart_relative + (sliceEnd - sliceStart);

				float* f_out_chunk = &f_out[uint64(sliceStart) * uint64(N_2 * N_3)];
				float* f_in_chunk = &f_in[uint64(sliceStart_pad) * uint64(N_2 * N_3)];
				int whichGPU = params.whichGPUs[omp_get_thread_num()];

				blurFilter(f_in_chunk, numSlices_pad, N_2, N_3, FWHM, 3, 0, true, whichGPU, sliceStart_relative, sliceEnd_relative, f_out_chunk);
			}
			free(f_in);

			return true;
		}
	}
	else
		return blurFilter(f, N_1, N_2, N_3, FWHM, 3, 0, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}







bool tomographicModels::MeanOrVarianceFilter(float* f, int N_1, int N_2, int N_3, int r, int order, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (params.whichGPU < 0)
	{
		printf("Error: this function is currently only implemented for GPU processing!\n");
		return false;
	}
	float numVol = 1.0;
	if (data_on_cpu)
		numVol = 2.0;
	else
		numVol = 1.0;

	uint64 numElements = uint64(N_1) * uint64(N_2) * uint64(N_3);
	double dataSize = 4.0 * double(numElements) / pow(2.0, 30.0);
	//uint64 maxElements = 2147483646;

	if (getAvailableGPUmemory(params.whichGPU) < numVol * dataSize /*|| numElements > maxElements*/)
	{
		if (data_on_cpu == false)
		{
			printf("Error: Insufficient GPU memory for this operation!\n");
			return false;
		}
		else
		{
			float* f_out = f;
			float* f_in = (float*)malloc(sizeof(float) * numElements);
			equal_cpu(f_in, f_out, N_1, N_2, N_3);

			// do chunking
			int numSlices = std::min(N_1, maxSlicesForChunking);
			while (getAvailableGPUmemory(params.whichGPU) < numVol * double(numSlices) / double(N_1) * dataSize)
			{
				numSlices = numSlices / 2;
				if (numSlices < 1)
				{
					numSlices = 1;
					break;
				}
			}
			int numChunks = int(ceil(float(N_1) / float(numSlices)));

			//printf("number of slices per chunk: %d\n", numSlices);

			omp_set_num_threads(std::min(int(params.whichGPUs.size()), omp_get_num_procs()));
			#pragma omp parallel for schedule(dynamic)
			for (int ichunk = 0; ichunk < numChunks; ichunk++)
			{
				int sliceStart = ichunk * numSlices;
				int sliceEnd = std::min(N_1 - 1, sliceStart + numSlices - 1);

				int sliceStart_pad = std::max(0, sliceStart - 1);
				int sliceEnd_pad = std::min(N_1 - 1, sliceEnd + 1);
				int numSlices_pad = sliceEnd_pad - sliceStart_pad + 1;

				int sliceStart_relative = sliceStart - sliceStart_pad;
				int sliceEnd_relative = sliceStart_relative + (sliceEnd - sliceStart);

				float* f_out_chunk = &f_out[uint64(sliceStart) * uint64(N_2 * N_3)];
				float* f_in_chunk = &f_in[uint64(sliceStart_pad) * uint64(N_2 * N_3)];
				int whichGPU = params.whichGPUs[omp_get_thread_num()];

				//medianFilter(f_in_chunk, numSlices_pad, N_2, N_3, threshold, w, true, whichGPU, sliceStart_relative, sliceEnd_relative, f_out_chunk);
				momentFilter(f, N_1, N_2, N_3, r, order, data_on_cpu, whichGPU, sliceStart_relative, sliceEnd_relative, f_out_chunk);
			}
			free(f_in);

			return true;
		}
	}
	else
		return momentFilter(f, N_1, N_2, N_3, r, order, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}





bool tomographicModels::BilateralFilter(float* f, int N_1, int N_2, int N_3, float spatialFWHM, float intensityFWHM, float scale, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (f == NULL || N_1 <= 0 || N_2 <= 0 || N_3 <= 0 || spatialFWHM <= 0.0 || intensityFWHM <= 0.0)
	{
		printf("Error: BilateralFilter invalid arguments!\n");
		return false;
	}

	int numVol;
	if (data_on_cpu)
		numVol = 2;
	else
		numVol = 1;
	if (scale > 1.0)
		numVol += 1;
	double memNeeded = 4.0 * double(numVol) * double(N_1) * double(N_2) * double(N_3) / pow(2.0, 30.0);
	if (getAvailableGPUmemory(params.whichGPU) < memNeeded)
	{
		printf("Error: BilateralFilter not enough GPU memory available for this operation!\n");
		printf("GPU memory needed: %f GB\n", memNeeded);
		printf("GPU memory available: %f GB\n", getAvailableGPUmemory(params.whichGPU));
		printf("It is possible to break this calculation into smaller pieces which would enable this algorithm to work.\n");
		printf("We plan to fix this in a future release, but if you encountered this error, please submit an issue on the github page.\n");
		return false;
	}
	else
		return scaledBilateralFilter(f, N_1, N_2, N_3, spatialFWHM, intensityFWHM, scale, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}


bool tomographicModels::PriorBilateralFilter(float* f, int N_1, int N_2, int N_3, float spatialFWHM, float intensityFWHM, float* prior, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (f == NULL || N_1 <= 0 || N_2 <= 0 || N_3 <= 0 || spatialFWHM <= 0.0 || intensityFWHM <= 0.0)
	{
		printf("Error: PriorBilateralFilter invalid arguments!\n");
		return false;
	}

	int numVol;
	if (data_on_cpu)
		numVol = 3;
	else
		numVol = 1;
	double memNeeded = 4.0 * double(numVol) * double(N_1) * double(N_2) * double(N_3) / pow(2.0, 30.0);
	if (getAvailableGPUmemory(params.whichGPU) < memNeeded)
	{
		printf("Error: PriorBilateralFilter not enough GPU memory available for this operation!\n");
		printf("GPU memory needed: %f GB\n", memNeeded);
		printf("GPU memory available: %f GB\n", getAvailableGPUmemory(params.whichGPU));
		printf("It is possible to break this calculation into smaller pieces which would enable this algorithm to work.\n");
		printf("We plan to fix this in a future release, but if you encountered this error, please submit an issue on the github page.\n");
		return false;
	}
	else
		return priorBilateralFilter(f, N_1, N_2, N_3, spatialFWHM, intensityFWHM, prior, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}





bool tomographicModels::GuidedFilter(float* f, int N_1, int N_2, int N_3, int r, float epsilon, int numIter, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (f == NULL || N_1 <= 0 || N_2 <= 0 || N_3 <= 0 || r <= 0 || epsilon <= 0.0)
	{
		printf("Error: GuidedFilter invalid arguments!\n");
		return false;
	}

	int numVol;
	if (data_on_cpu)
		numVol = 3;
	else
		numVol = 2;
	double memNeeded = 4.0 * double(numVol) * double(N_1) * double(N_2) * double(N_3) / pow(2.0, 30.0);
	if (getAvailableGPUmemory(params.whichGPU) < memNeeded)
	{
		printf("Error: GuidedFilter not enough GPU memory available for this operation!\n");
		printf("GPU memory needed: %f GB\n", memNeeded);
		printf("GPU memory available: %f GB\n", getAvailableGPUmemory(params.whichGPU));
		printf("It is possible to break this calculation into smaller pieces which would enable this algorithm to work.\n");
		printf("We plan to fix this in a future release, but if you encountered this error, please submit an issue on the github page.\n");
		return false;
	}
	else
		return guidedFilter(f, N_1, N_2, N_3, r, epsilon, numIter, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}




bool tomographicModels::dictionaryDenoising(float* f, int N_1, int N_2, int N_3, float* dictionary, int numElements, int N_d1, int N_d2, int N_d3, float epsilon, int sparsityThreshold, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (f == NULL || dictionary == NULL || N_1 <= 0 || N_2 <= 0 || N_3 <= 0 || numElements <= 0 || N_d1 <= 0 || N_d2 <= 0 || N_d3 <= 0)
	{
		printf("Error: dictionaryDenoising invalid arguments!\n");
		return false;
	}
	if (sparsityThreshold < 1 || sparsityThreshold > numElements || epsilon < 0.0)
	{
		printf("Error: dictionaryDenoising invalid arguments!\n");
		return false;
	}
	double memNeeded = matchingPursuit_memory(N_1, N_2, N_3, numElements, N_d1, N_d2, N_d3, sparsityThreshold);
	//printf("GPU memory needed: %f GB\n", memNeeded);
	if (getAvailableGPUmemory(params.whichGPU) < memNeeded)
	{
		printf("Error: dictionaryDenoising not enough GPU memory available for this operation!\n");
		printf("GPU memory needed: %f GB\n", memNeeded);
		printf("GPU memory available: %f GB\n", getAvailableGPUmemory(params.whichGPU));
		printf("It is possible to break this calculation into smaller pieces which would enable this algorithm to work.\n");
		printf("We plan to fix this in a future release, but if you encountered this error, please submit an issue on the github page.\n");
		return false;
	}
	else
		return matchingPursuit(f, N_1, N_2, N_3, dictionary, numElements, N_d1, N_d2, N_d3, epsilon, sparsityThreshold, data_on_cpu, params.whichGPU);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}




bool tomographicModels::TV_denoise(float* f, int N_1, int N_2, int N_3, float delta, float beta, float p, int numIter, bool doMean, bool data_on_cpu)
{
#ifndef __USE_CPU
	if (params.whichGPU < 0)
	{
		printf("Error: this function is currently only implemented for GPU processing!\n");
		return false;
	}
	float numVol = 1.0;
	if (data_on_cpu)
		numVol = 3.0;
	else
		numVol = 2.0;

	uint64 numElements = uint64(N_1) * uint64(N_2) * uint64(N_3);
	double dataSize = 4.0 * double(numElements) / pow(2.0, 30.0);
	

	if (getAvailableGPUmemory(params.whichGPU) < numVol * dataSize)
	{
		if (data_on_cpu == false)
		{
			printf("Error: Insufficient GPU memory for this operation!\n");
			return false;
		}
		else
		{
			float* f_0 = (float*)malloc(sizeof(float) * uint64(N_1) * uint64(N_2) * uint64(N_3));
			equal_cpu(f_0, f, N_1, N_2, N_3);
			float* d = (float*)malloc(sizeof(float) * uint64(N_1) * uint64(N_2) * uint64(N_3));
			for (int iter = 0; iter < numIter; iter++)
			{
				TVgradient(f, d, N_1, N_2, N_3, delta, beta, p, doMean, true);
				float num = innerProduct_cpu(d, d, N_1, N_2, N_3);
				float denom = TVquadForm(f, d, N_1, N_2, N_3, delta, beta, p, true);
				if (denom <= 1.0e-16)
					break;
				float stepSize = num / denom;
				scale_cpu(f, 1.0 - stepSize, N_1, N_2, N_3);
				sub_cpu(d, f_0, N_1, N_2, N_3);
				scalarAdd_cpu(f, -stepSize, d, N_1, N_2, N_3);
			}
			free(f_0);
			free(d);
			return true;
		}
	}
	else
		return TVdenoise(f, N_1, N_2, N_3, delta, beta, p, numIter, data_on_cpu, params.whichGPU, params.numTVneighbors, doMean);
#else
	printf("Error: GPU routines not included in this release!\n");
	return false;
#endif
}