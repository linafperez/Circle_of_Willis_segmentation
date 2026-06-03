#include "MRAProcessor.h"

#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <itkImageRegionConstIterator.h>
#include <itkRescaleIntensityImageFilter.h>
#include <itkSigmoidImageFilter.h>
#include <itkCurvatureAnisotropicDiffusionImageFilter.h>

// General operations functions implemented in general_operations.cpp
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

namespace fs = std::filesystem;

MRAProcessor::MRAProcessor(const MRAParameters& parametersValue)
  : parameters(parametersValue)
{
}

// Preprocess all cropped MRA images
void MRAProcessor::preprocessImageFolder(
  const std::string& inputImageFolder,
  const std::string& outputImageFolder
)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Preprocessing MRA image: " << imageFileName << std::endl;

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer preprocessedImage = preprocessImage(inputImage);

    std::string outputImageFileName = buildPreprocessedOutputFileName(
      imageFileName,
      outputImageFolder
    );

    writeImage(preprocessedImage, outputImageFileName);
  }
}

// Complete MRA preprocessing pipeline
TImage::Pointer MRAProcessor::preprocessImage(TImage::Pointer inputImage) const
{
  TImage::Pointer sigmoidImage = applyAdaptiveSigmoidWindow(inputImage);

  TImage::Pointer denoisedImage = reduceNoiseWithAdaptiveFilter(sigmoidImage);

  TImage::Pointer preprocessedImage = normalizeIntensity(denoisedImage);

  return preprocessedImage;
}

// Apply adaptive sigmoid intensity windowing for MRA
TImage::Pointer MRAProcessor::applyAdaptiveSigmoidWindow(TImage::Pointer inputImage) const
{
  typedef itk::SigmoidImageFilter<TImage, TImage> TSigmoidFilter;

  double lowerIntensity = computeImagePercentile(
    inputImage,
    parameters.windowLowerPercentile
  );

  double upperIntensity = computeImagePercentile(
    inputImage,
    parameters.windowUpperPercentile
  );

  if (upperIntensity <= lowerIntensity)
  {
    upperIntensity = lowerIntensity + 1.0;
  }

  double beta = (lowerIntensity + upperIntensity) / 2.0;
  double alpha = (upperIntensity - lowerIntensity) / 6.0;

  if (alpha <= 0.0)
  {
    alpha = 1.0;
  }

  std::cout << "Adaptive sigmoid MRA window: "
            << "lowerIntensity = " << lowerIntensity
            << ", upperIntensity = " << upperIntensity
            << ", alpha = " << alpha
            << ", beta = " << beta
            << std::endl;

  TSigmoidFilter::Pointer sigmoidFilter = TSigmoidFilter::New();

  sigmoidFilter->SetInput(inputImage);
  sigmoidFilter->SetOutputMinimum(parameters.normalizedMinimum);
  sigmoidFilter->SetOutputMaximum(parameters.normalizedMaximum);
  sigmoidFilter->SetAlpha(alpha);
  sigmoidFilter->SetBeta(beta);

  try
  {
    sigmoidFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error applying MRA adaptive sigmoid windowing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = sigmoidFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Reduce noise using an adaptive anisotropic diffusion filter
TImage::Pointer MRAProcessor::reduceNoiseWithAdaptiveFilter(TImage::Pointer inputImage) const
{
  typedef itk::CurvatureAnisotropicDiffusionImageFilter<TImage, TImage> TDiffusionFilter;

  TDiffusionFilter::Pointer diffusionFilter = TDiffusionFilter::New();

  diffusionFilter->SetInput(inputImage);
  diffusionFilter->SetNumberOfIterations(parameters.diffusionIterations);
  diffusionFilter->SetTimeStep(parameters.diffusionTimeStep);
  diffusionFilter->SetConductanceParameter(parameters.diffusionConductance);

  try
  {
    diffusionFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error reducing MRA noise with adaptive filter." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = diffusionFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Normalize image intensities to the range defined in the MRA parameters
TImage::Pointer MRAProcessor::normalizeIntensity(TImage::Pointer inputImage) const
{
  typedef itk::RescaleIntensityImageFilter<TImage, TImage> TRescaleFilter;

  TRescaleFilter::Pointer rescaleFilter = TRescaleFilter::New();

  rescaleFilter->SetInput(inputImage);
  rescaleFilter->SetOutputMinimum(parameters.normalizedMinimum);
  rescaleFilter->SetOutputMaximum(parameters.normalizedMaximum);

  try
  {
    rescaleFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error normalizing MRA image intensities." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = rescaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Compute an intensity percentile from the input image
double MRAProcessor::computeImagePercentile(
  TImage::Pointer inputImage,
  double percentile
) const
{
  if (percentile < 0.0 || percentile > 100.0)
  {
    throw std::runtime_error("Percentile must be between 0 and 100.");
  }

  std::vector<double> values;

  TImage::RegionType region = inputImage->GetLargestPossibleRegion();
  values.reserve(region.GetNumberOfPixels());

  itk::ImageRegionConstIterator<TImage> iterator(inputImage, region);

  for (iterator.GoToBegin(); !iterator.IsAtEnd(); ++iterator)
  {
    double value = static_cast<double>(iterator.Get());

    if (std::isfinite(value))
    {
      values.push_back(value);
    }
  }

  if (values.empty())
  {
    throw std::runtime_error("Cannot compute percentile from an empty MRA image.");
  }

  std::sort(values.begin(), values.end());

  double position = (percentile / 100.0) * static_cast<double>(values.size() - 1);
  std::size_t lowerIndex = static_cast<std::size_t>(std::floor(position));
  std::size_t upperIndex = static_cast<std::size_t>(std::ceil(position));

  if (lowerIndex == upperIndex)
  {
    return values[lowerIndex];
  }

  double fraction = position - static_cast<double>(lowerIndex);

  return values[lowerIndex] * (1.0 - fraction) + values[upperIndex] * fraction;
}

// Build output file name for preprocessed images
std::string MRAProcessor::buildPreprocessedOutputFileName(
  const std::string& imageFileName,
  const std::string& outputImageFolder
) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionPreprocessing(
    imagePath.filename().string()
  );

  fs::path outputImageFileName =
    fs::path(outputImageFolder) / (baseName + "_preprocessed.nii.gz");

  return outputImageFileName.string();
}

// Check if a string ends with a suffix
bool MRAProcessor::endsWithPreprocessing(
  const std::string& text,
  const std::string& suffix
) const
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

// Remove NIfTI extension from a file name
std::string MRAProcessor::removeNiftiExtensionPreprocessing(
  const std::string& fileName
) const
{
  if (endsWithPreprocessing(fileName, ".nii.gz"))
  {
    return fileName.substr(0, fileName.size() - 7);
  }

  if (endsWithPreprocessing(fileName, ".nii"))
  {
    return fileName.substr(0, fileName.size() - 4);
  }

  return fs::path(fileName).stem().string();
}

// eof - MRAPreprocessing.cpp
