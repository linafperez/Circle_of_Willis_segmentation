#include "CTAProcessor.h"

#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <stdexcept>

#include <itkRescaleIntensityImageFilter.h>
#include <itkIntensityWindowingImageFilter.h>
#include <itkCurvatureAnisotropicDiffusionImageFilter.h>

// General operations functions implemented in general_operations.cpp
std::vector<std::string> listImageFiles(const std::string& inputImageFolder);
TImage::Pointer readImage(const std::string& imageFileName);
void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName);

namespace fs = std::filesystem;

CTAProcessor::CTAProcessor(const CTAParameters& parametersValue): parameters(parametersValue){}

// Preprocess all cropped CTA images
void CTAProcessor::preprocessImageFolder(const std::string& inputImageFolder, const std::string& outputImageFolder)
{
  fs::create_directories(outputImageFolder);

  std::vector<std::string> imageFiles = listImageFiles(inputImageFolder);

  for (const std::string& imageFileName : imageFiles)
  {
    std::cout << "Preprocessing CTA image: " << imageFileName << std::endl;

    TImage::Pointer inputImage = readImage(imageFileName);

    TImage::Pointer preprocessedImage = preprocessImage(inputImage);

    std::string outputImageFileName = buildPreprocessedOutputFileName(imageFileName, outputImageFolder);

    writeImage(preprocessedImage, outputImageFileName);
  }
}

// Complete CTA preprocessing pipeline
TImage::Pointer CTAProcessor::preprocessImage(TImage::Pointer inputImage) const
{
  TImage::Pointer windowedImage = applyFixedIntensityWindow(inputImage);

  TImage::Pointer denoisedImage = reduceNoiseWithAdaptiveFilter(windowedImage);

  TImage::Pointer preprocessedImage = normalizeIntensity(denoisedImage);

  return preprocessedImage;
}

// Apply fixed linear intensity windowing for CTA
TImage::Pointer CTAProcessor::applyFixedIntensityWindow(TImage::Pointer inputImage) const
{
  typedef itk::IntensityWindowingImageFilter<TImage, TImage> TWindowingFilter;

  TWindowingFilter::Pointer windowingFilter = TWindowingFilter::New();

  windowingFilter->SetInput(inputImage);
  windowingFilter->SetWindowMinimum(parameters.windowMinimum);
  windowingFilter->SetWindowMaximum(parameters.windowMaximum);
  windowingFilter->SetOutputMinimum(parameters.normalizedMinimum);
  windowingFilter->SetOutputMaximum(parameters.normalizedMaximum);

  try
  {
    windowingFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error applying CTA fixed intensity windowing." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = windowingFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Reduce noise using an adaptive anisotropic diffusion filter
TImage::Pointer CTAProcessor::reduceNoiseWithAdaptiveFilter(TImage::Pointer inputImage) const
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
    std::cerr << "Error reducing CTA noise with adaptive filter." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = diffusionFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Normalize image intensities to the range defined in the CTA parameters
TImage::Pointer CTAProcessor::normalizeIntensity(TImage::Pointer inputImage) const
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
    std::cerr << "Error normalizing CTA image intensities." << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  TImage::Pointer outputImage = rescaleFilter->GetOutput();
  outputImage->DisconnectPipeline();

  return outputImage;
}

// Build output file name for preprocessed images
std::string CTAProcessor::buildPreprocessedOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder) const
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtensionPreprocessing(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_preprocessed.nii.gz");

  return outputImageFileName.string();
}

// Check if a string ends with a suffix
bool CTAProcessor::endsWithPreprocessing(const std::string& text, const std::string& suffix) const
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

// Remove NIfTI extension from a file name
std::string CTAProcessor::removeNiftiExtensionPreprocessing(const std::string& fileName) const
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

// eof - CTAPreprocessing.cpp
