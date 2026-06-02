#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include <itkImage.h>
#include <itkImageFileReader.h>
#include <itkImageFileWriter.h>
#include <itkRegionOfInterestImageFilter.h>
#include <itkNiftiImageIOFactory.h>

// Image type
const unsigned int Dimension = 3;
typedef float TPixel;
typedef itk::Image<TPixel, Dimension> TImage;
typedef itk::ImageFileReader<TImage> TReader;
typedef itk::ImageFileWriter<TImage> TWriter;
typedef itk::RegionOfInterestImageFilter<TImage, TImage> TCropFilter;

const long ROI_PADDING_BY_AXIS[Dimension] = {50, 50, 30};

namespace fs = std::filesystem;

// Internal structure for ROI metadata
struct RoiMetadata
{
  TImage::SizeType size;
  TImage::IndexType index;
};

// Internal function signatures
bool endsWith(const std::string& text, const std::string& suffix);
std::string removeNiftiExtension(const std::string& fileName);
RoiMetadata readRoiMetadata(const std::string& roiMetadataFileName);
void registerImageIOFactories();

// General operations functions
std::vector<std::string> listImageFiles(const std::string& inputImageFolder)
{
  std::vector<std::string> imageFiles;

  if (!fs::exists(inputImageFolder))
  {
    throw std::runtime_error("Input image folder does not exist: " + inputImageFolder);
  }

  for (const fs::directory_entry& entry : fs::directory_iterator(inputImageFolder))
  {
    if (!entry.is_regular_file())
    {
      continue;
    }

    std::string fileName = entry.path().filename().string();

    if (endsWith(fileName, ".nii") || endsWith(fileName, ".nii.gz"))
    {
      imageFiles.push_back(entry.path().string());
    }
  }

  std::sort(imageFiles.begin(), imageFiles.end());

  if (imageFiles.empty())
  {
    throw std::runtime_error("No NIfTI images were found in: " + inputImageFolder);
  }

  return imageFiles;
}

std::string buildRoiMetadataFileName(const std::string& imageFileName, const std::string& roiMetadataFolder)
{
  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtension(imagePath.filename().string());

  const std::string suffix = "_0000";
  if (endsWith(baseName, suffix))
  {
    baseName = baseName.substr(0, baseName.size() - suffix.size());
  }

  fs::path roiMetadataFileName = fs::path(roiMetadataFolder) / (baseName + ".txt");

  if (!fs::exists(roiMetadataFileName))
  {
    throw std::runtime_error("ROI metadata file does not exist: " + roiMetadataFileName.string());
  }

  return roiMetadataFileName.string();
}

std::string buildOutputFileName(const std::string& imageFileName, const std::string& outputImageFolder)
{
  fs::create_directories(outputImageFolder);

  fs::path imagePath(imageFileName);

  std::string baseName = removeNiftiExtension(imagePath.filename().string());

  fs::path outputImageFileName = fs::path(outputImageFolder) / (baseName + "_cropped.nii.gz");

  return outputImageFileName.string();
}

TImage::Pointer readImage(const std::string& imageFileName)
{
  registerImageIOFactories();

  TReader::Pointer reader = TReader::New();
  reader->SetFileName(imageFileName);

  try
  {
    reader->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error reading image: " << imageFileName << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  return reader->GetOutput();
}

TImage::Pointer cutImage(TImage::Pointer inputImage, const std::string& roiMetadataFileName)
{
  RoiMetadata roiMetadata = readRoiMetadata(roiMetadataFileName);

  TImage::RegionType inputRegion = inputImage->GetLargestPossibleRegion();
  TImage::IndexType inputStart = inputRegion.GetIndex();
  TImage::SizeType inputSize = inputRegion.GetSize();

  TImage::IndexType paddedIndex;
  TImage::SizeType paddedSize;

  for (unsigned int d = 0; d < Dimension; d++)
  {
    long imageStart = static_cast<long>(inputStart[d]);
    long imageEnd = imageStart + static_cast<long>(inputSize[d]);

    long roiStart = static_cast<long>(roiMetadata.index[d]);
    long roiEnd = roiStart + static_cast<long>(roiMetadata.size[d]);

    if (roiStart < imageStart)
    {
      throw std::runtime_error("ROI location is outside image bounds in: " + roiMetadataFileName);
    }

    if (roiEnd > imageEnd)
    {
      throw std::runtime_error("ROI size exceeds image bounds in: " + roiMetadataFileName);
    }

    long paddedStart = std::max(imageStart, roiStart - ROI_PADDING_BY_AXIS[d]);
    long paddedEnd = std::min(imageEnd, roiEnd + ROI_PADDING_BY_AXIS[d]);

    paddedIndex[d] = paddedStart;
    paddedSize[d] = static_cast<unsigned long>(paddedEnd - paddedStart);
  }

  TImage::RegionType roiRegion;
  roiRegion.SetIndex(paddedIndex);
  roiRegion.SetSize(paddedSize);

  TCropFilter::Pointer cropFilter = TCropFilter::New();
  cropFilter->SetInput(inputImage);
  cropFilter->SetRegionOfInterest(roiRegion);

  try
  {
    cropFilter->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error cropping image using ROI metadata: " << roiMetadataFileName << std::endl;
    std::cerr << err << std::endl;
    throw;
  }

  return cropFilter->GetOutput();
}

void writeImage(TImage::Pointer outputImage, const std::string& outputImageFileName)
{
  registerImageIOFactories();

  fs::path outputPath(outputImageFileName);
  fs::create_directories(outputPath.parent_path());

  TWriter::Pointer writer = TWriter::New();
  writer->SetInput(outputImage);
  writer->SetFileName(outputImageFileName);

  try
  {
    writer->Update();
  }
  catch (itk::ExceptionObject& err)
  {
    std::cerr << "Error writing image: " << outputImageFileName << std::endl;
    std::cerr << err << std::endl;
    throw;
  }
}

void registerImageIOFactories()
{
  static bool registered = false;

  if (!registered)
  {
    itk::NiftiImageIOFactory::RegisterOneFactory();
    registered = true;
  }
}

bool endsWith(const std::string& text, const std::string& suffix)
{
  if (suffix.size() > text.size())
  {
    return false;
  }

  return std::equal(suffix.rbegin(), suffix.rend(), text.rbegin());
}

std::string removeNiftiExtension(const std::string& fileName)
{
  if (endsWith(fileName, ".nii.gz"))
  {
    return fileName.substr(0, fileName.size() - 7);
  }

  if (endsWith(fileName, ".nii"))
  {
    return fileName.substr(0, fileName.size() - 4);
  }

  return fs::path(fileName).stem().string();
}

RoiMetadata readRoiMetadata(const std::string& roiMetadataFileName)
{
  std::ifstream file(roiMetadataFileName);

  if (!file.is_open())
  {
    throw std::runtime_error("Could not open ROI metadata file: " + roiMetadataFileName);
  }

  RoiMetadata roiMetadata;
  bool foundSize = false;
  bool foundLocation = false;

  std::string line;

  while (std::getline(file, line))
  {
    if (line.find("Size") != std::string::npos)
    {
      std::size_t colonPosition = line.find(":");

      if (colonPosition == std::string::npos)
      {
        throw std::runtime_error("Invalid Size line in ROI metadata file: " + roiMetadataFileName);
      }

      std::stringstream values(line.substr(colonPosition + 1));

      for (unsigned int d = 0; d < Dimension; d++)
      {
        values >> roiMetadata.size[d];
      }

      foundSize = true;
    }

    if (line.find("Location") != std::string::npos)
    {
      std::size_t colonPosition = line.find(":");

      if (colonPosition == std::string::npos)
      {
        throw std::runtime_error("Invalid Location line in ROI metadata file: " + roiMetadataFileName);
      }

      std::stringstream values(line.substr(colonPosition + 1));

      for (unsigned int d = 0; d < Dimension; d++)
      {
        values >> roiMetadata.index[d];
      }

      foundLocation = true;
    }
  }

  if (!foundSize)
  {
    throw std::runtime_error("Size was not found in ROI metadata file: " + roiMetadataFileName);
  }

  if (!foundLocation)
  {
    throw std::runtime_error("Location was not found in ROI metadata file: " + roiMetadataFileName);
  }

  return roiMetadata;
}

// eof - general_operations.cpp
