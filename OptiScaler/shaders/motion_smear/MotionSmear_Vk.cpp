#include "pch.h"
#include "MotionSmear_Vk.h"

#include <State.h>
#include <misc/DeferredRelease.h>

#include "precompile/MotionSmear_Prepare_Shader_Vk.h"
#include "precompile/MotionSmear_TileMax_Shader_Vk.h"
#include "precompile/MotionSmear_Apply_Shader_Vk.h"

using namespace MotionSmear;

namespace
{
VkAccessFlags AccessForLayout(VkImageLayout InLayout)
{
    switch (InLayout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return 0;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return VK_ACCESS_SHADER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return VK_ACCESS_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_TRANSFER_WRITE_BIT;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_GENERAL:
    default:
        return VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    }
}

VkPipelineStageFlags StageForLayout(VkImageLayout InLayout)
{
    switch (InLayout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        return VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_PIPELINE_STAGE_TRANSFER_BIT;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_GENERAL:
    default:
        return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}
} // namespace

bool MotionSmear_Vk::IsDepthFormat(VkFormat InFormat)
{
    switch (InFormat)
    {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

VkImageAspectFlags MotionSmear_Vk::AspectFor(VkFormat InFormat)
{
    return IsDepthFormat(InFormat) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

VkFormat MotionSmear_Vk::ColorViewFormat(VkFormat InFormat)
{
    // Read and store raw values like the rest of the chain; sRGB formats cannot be storage images
    switch (InFormat)
    {
    case VK_FORMAT_R8G8B8A8_SRGB:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default:
        return InFormat;
    }
}

void MotionSmear_Vk::Transition(VkCommandBuffer InCmdBuffer, VkImage InImage, VkFormat InFormat,
                                VkImageLayout InOldLayout, VkImageLayout InNewLayout)
{
    if (InImage == VK_NULL_HANDLE || InOldLayout == InNewLayout)
        return;

    VkImageMemoryBarrier barrier {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = InOldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                ? VK_ACCESS_MEMORY_WRITE_BIT
                                : AccessForLayout(InOldLayout);
    barrier.dstAccessMask = AccessForLayout(InNewLayout);
    barrier.oldLayout = InOldLayout;
    barrier.newLayout = InNewLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = InImage;
    barrier.subresourceRange = { AspectFor(InFormat), 0, 1, 0, 1 };

    auto srcStage = InOldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                        ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                        : StageForLayout(InOldLayout);
    auto dstStage = StageForLayout(InNewLayout);

    if (dstStage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
        dstStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

    vkCmdPipelineBarrier(InCmdBuffer, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void MotionSmear_Vk::Transition(VkCommandBuffer InCmdBuffer, Image& InImage, VkImageLayout InNewLayout)
{
    Transition(InCmdBuffer, InImage.image, InImage.format, InImage.layout, InNewLayout);
    InImage.layout = InNewLayout;
}

bool MotionSmear_Vk::CreateImage(Image& OutImage, uint32_t InWidth, uint32_t InHeight, VkFormat InFormat,
                                 VkImageUsageFlags InUsage, bool InSharedQueues)
{
    VkImageCreateInfo imageInfo {};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = { InWidth, InHeight, 1 };
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = InFormat;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = InUsage;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;

    if (InSharedQueues && _queueFamilyCount == 2)
    {
        imageInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        imageInfo.queueFamilyIndexCount = _queueFamilyCount;
        imageInfo.pQueueFamilyIndices = _queueFamilies;
    }
    else
    {
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    if (vkCreateImage(_device, &imageInfo, nullptr, &OutImage.image) != VK_SUCCESS)
    {
        LOG_ERROR("[{0}] vkCreateImage failed", _name);
        return false;
    }

    VkMemoryRequirements memReq {};
    vkGetImageMemoryRequirements(_device, OutImage.image, &memReq);

    VkMemoryAllocateInfo allocInfo {};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex =
        FindMemoryType(_physicalDevice, memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    if (allocInfo.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(_device, &allocInfo, nullptr, &OutImage.memory) != VK_SUCCESS)
    {
        LOG_ERROR("[{0}] vkAllocateMemory failed", _name);
        vkDestroyImage(_device, OutImage.image, nullptr);
        OutImage = {};
        return false;
    }

    vkBindImageMemory(_device, OutImage.image, OutImage.memory, 0);

    VkImageViewCreateInfo viewInfo {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = OutImage.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = InFormat;
    viewInfo.subresourceRange = { AspectFor(InFormat), 0, 1, 0, 1 };

    if (vkCreateImageView(_device, &viewInfo, nullptr, &OutImage.view) != VK_SUCCESS)
    {
        LOG_ERROR("[{0}] vkCreateImageView failed", _name);
        vkDestroyImage(_device, OutImage.image, nullptr);
        vkFreeMemory(_device, OutImage.memory, nullptr);
        OutImage = {};
        return false;
    }

    OutImage.format = InFormat;
    OutImage.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    OutImage.width = InWidth;
    OutImage.height = InHeight;
    return true;
}

void MotionSmear_Vk::ReleaseImage(Image& InImage)
{
    if (InImage.image == VK_NULL_HANDLE && InImage.view == VK_NULL_HANDLE && InImage.memory == VK_NULL_HANDLE)
        return;

    auto device = _device;
    auto view = InImage.view;
    auto image = InImage.image;
    auto memory = InImage.memory;
    InImage = {};

    DeferredRelease::Enqueue(
        [device, view, image, memory]()
        {
            if (view != VK_NULL_HANDLE)
                vkDestroyImageView(device, view, nullptr);
            if (image != VK_NULL_HANDLE)
                vkDestroyImage(device, image, nullptr);
            if (memory != VK_NULL_HANDLE)
                vkFreeMemory(device, memory, nullptr);
        },
        (uint64_t) device);
}

bool MotionSmear_Vk::EnsureImage(Image& InImage, uint32_t InWidth, uint32_t InHeight, VkFormat InFormat,
                                 VkImageUsageFlags InUsage, bool InSharedQueues)
{
    if (InImage.image != VK_NULL_HANDLE)
    {
        if (InImage.width == InWidth && InImage.height == InHeight && InImage.format == InFormat)
            return true;

        ReleaseImage(InImage);
    }

    return CreateImage(InImage, InWidth, InHeight, InFormat, InUsage, InSharedQueues);
}

bool MotionSmear_Vk::SupportsStorageWrite(VkFormat InFormat)
{
    if (InFormat == _storageCheckedFormat)
        return _storageCheckedResult;

    VkFormatProperties props {};
    vkGetPhysicalDeviceFormatProperties(_physicalDevice, InFormat, &props);

    bool result = (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;

    if (!result)
        LOG_WARN("[{0}] Format {1} does not support storage image writes, smear disabled", _name, (uint32_t) InFormat);

    _storageCheckedFormat = InFormat;
    _storageCheckedResult = result;
    return result;
}

VkImageView MotionSmear_Vk::ExternalView(VkImage InImage, VkFormat InFormat)
{
    if (InImage == VK_NULL_HANDLE || InFormat == VK_FORMAT_UNDEFINED)
        return VK_NULL_HANDLE;

    // Key by image handle and view format; handles are unique while alive
    const uint64_t key = (uint64_t) InImage ^ ((uint64_t) InFormat * 0x9e3779b97f4a7c15ull);

    if (auto it = _externalViews.find(key); it != _externalViews.end())
        return it->second;

    VkImageViewCreateInfo viewInfo {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = InImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = InFormat;
    viewInfo.subresourceRange = { AspectFor(InFormat), 0, 1, 0, 1 };

    VkImageView view = VK_NULL_HANDLE;

    if (vkCreateImageView(_device, &viewInfo, nullptr, &view) != VK_SUCCESS)
    {
        LOG_ERROR("[{0}] vkCreateImageView failed for external image", _name);
        return VK_NULL_HANDLE;
    }

    _externalViews.emplace(key, view);
    return view;
}

VkDescriptorBufferInfo MotionSmear_Vk::WriteSlotConstants(uint32_t InSlot, const void* InData, VkDeviceSize InSize)
{
    const auto offset = _constantStride * InSlot;
    const auto copySize = std::min(InSize, _constantStride);

    if (_mappedConstantBuffer != nullptr)
        std::memcpy((uint8_t*) _mappedConstantBuffer + offset, InData, (size_t) copySize);

    return { _constantBuffer, offset, copySize };
}

void MotionSmear_Vk::UpdateSet(uint32_t InSlot, const VkImageView InSrvs[SrvCount], const VkImageView InUavs[UavCount],
                               const VkDescriptorBufferInfo& InUbo)
{
    VkDescriptorSet set = _descriptorSets[InSlot];

    VkDescriptorImageInfo srvInfos[SrvCount] {};
    VkDescriptorImageInfo uavInfos[UavCount] {};
    VkDescriptorImageInfo samplerInfos[SamplerCount] {};
    VkWriteDescriptorSet writes[SrvCount + UavCount + SamplerCount + 1] {};
    uint32_t w = 0;

    for (uint32_t i = 0; i < SrvCount; i++)
    {
        const bool isDummy = InSrvs[i] == VK_NULL_HANDLE;
        srvInfos[i] = { VK_NULL_HANDLE, isDummy ? _dummy.view : InSrvs[i],
                        isDummy ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[w++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, SrvBase + i, 0, 1,
                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,       &srvInfos[i], nullptr, nullptr };
    }

    for (uint32_t i = 0; i < UavCount; i++)
    {
        uavInfos[i] = { VK_NULL_HANDLE, InUavs[i] != VK_NULL_HANDLE ? InUavs[i] : _dummy.view,
                        VK_IMAGE_LAYOUT_GENERAL };
        writes[w++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, UavBase + i, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,       &uavInfos[i], nullptr, nullptr };
    }

    samplerInfos[0] = { _pointSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    samplerInfos[1] = { _textureSampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };

    for (uint32_t i = 0; i < SamplerCount; i++)
    {
        writes[w++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, SamplerBase + i, 0, 1,
                        VK_DESCRIPTOR_TYPE_SAMPLER,             &samplerInfos[i], nullptr, nullptr };
    }

    writes[w++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, UboBinding, 0, 1,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,      nullptr, &InUbo, nullptr };

    vkUpdateDescriptorSets(_device, w, writes, 0, nullptr);
}

bool MotionSmear_Vk::CopyToOutput(VkCommandBuffer InCmdBuffer, const ApplyInputs& InParams)
{
    if (InCmdBuffer == VK_NULL_HANDLE || InParams.color == VK_NULL_HANDLE || InParams.output == VK_NULL_HANDLE ||
        InParams.width == 0 || InParams.height == 0)
    {
        return false;
    }

    if (InParams.color == InParams.output)
        return true;

    Transition(InCmdBuffer, InParams.color, InParams.colorFormat, InParams.colorLayout,
               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(InCmdBuffer, InParams.output, InParams.outputFormat, InParams.outputLayout,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkImageCopy region {};
    region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.extent = { InParams.width, InParams.height, 1 };

    vkCmdCopyImage(InCmdBuffer, InParams.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, InParams.output,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    Transition(InCmdBuffer, InParams.output, InParams.outputFormat, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               InParams.outputLayout);
    Transition(InCmdBuffer, InParams.color, InParams.colorFormat, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               InParams.colorLayout);

    return true;
}

bool MotionSmear_Vk::Prepare(VkCommandBuffer InCmdBuffer, uint32_t InFrameIndex, const PrepareInputs& InParams)
{
    if (!_init || InCmdBuffer == VK_NULL_HANDLE || InParams.velocity == VK_NULL_HANDLE ||
        InParams.depth == VK_NULL_HANDLE || InParams.renderWidth == 0 || InParams.renderHeight == 0 ||
        InParams.velocityWidth == 0 || InParams.velocityHeight == 0 || InParams.depthWidth == 0 ||
        InParams.depthHeight == 0)
    {
        return false;
    }

    std::lock_guard<std::mutex> lock(_mutex);

    UpdateController(_controller, InParams.frameTimeMs);

    const uint32_t index = InFrameIndex % FieldCount;
    const uint32_t prev = (index + FieldCount - 1) % FieldCount;

    if (InParams.reset)
    {
        _fieldValid[index] = false;
        _lastPrepared = -1;
        return false;
    }

    VkImageView velView =
        InParams.velocityView != VK_NULL_HANDLE ? InParams.velocityView : ExternalView(InParams.velocity, InParams.velocityFormat);
    VkImageView depthView =
        InParams.depthView != VK_NULL_HANDLE ? InParams.depthView : ExternalView(InParams.depth, InParams.depthFormat);

    if (velView == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE)
    {
        _fieldValid[index] = false;
        return false;
    }

    const uint32_t tilesX = (InParams.depthWidth + TileSize - 1) / TileSize;
    const uint32_t tilesY = (InParams.depthHeight + TileSize - 1) / TileSize;

    const VkImageUsageFlags fieldUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    if (!EnsureImage(_field[index], InParams.depthWidth, InParams.depthHeight, VK_FORMAT_R16G16B16A16_SFLOAT,
                     fieldUsage, true) ||
        !EnsureImage(_tile[index], tilesX, tilesY, VK_FORMAT_R16G16_SFLOAT, fieldUsage, true))
    {
        _fieldValid[index] = false;
        return false;
    }

    if (_dummy.layout == VK_IMAGE_LAYOUT_UNDEFINED)
        Transition(InCmdBuffer, _dummy, VK_IMAGE_LAYOUT_GENERAL);

    const float renderWidth = (float) InParams.renderWidth;
    const float renderHeight = (float) InParams.renderHeight;
    const float mvWidth = InParams.displayResMVs ? (float) InParams.displayWidth : renderWidth;
    const float mvHeight = InParams.displayResMVs ? (float) InParams.displayHeight : renderHeight;

    const bool historyValid = _lastPrepared == (int) prev && _fieldValid[prev] && _field[prev].image != VK_NULL_HANDLE;

    PrepareConstants constants {};
    constants.MvScaleUV[0] = InParams.mvScaleX / std::max(mvWidth, 1.0f);
    constants.MvScaleUV[1] = InParams.mvScaleY / std::max(mvHeight, 1.0f);
    constants.FieldSize[0] = renderWidth;
    constants.FieldSize[1] = renderHeight;
    constants.InvFieldSize[0] = 1.0f / renderWidth;
    constants.InvFieldSize[1] = 1.0f / renderHeight;
    constants.VelUVScale[0] = mvWidth / (float) InParams.velocityWidth;
    constants.VelUVScale[1] = mvHeight / (float) InParams.velocityHeight;
    constants.DepthUVScale[0] = renderWidth / (float) InParams.depthWidth;
    constants.DepthUVScale[1] = renderHeight / (float) InParams.depthHeight;
    constants.HistUVScale[0] = historyValid ? _fieldUVScale[prev][0] : 1.0f;
    constants.HistUVScale[1] = historyValid ? _fieldUVScale[prev][1] : 1.0f;
    FillPrepareTuning(constants, _controller, InParams.invertedDepth, historyValid);

    const uint32_t prepSlot = PrepareSlot(index);
    const VkImageView prepSrvs[SrvCount] = { velView, depthView, historyValid ? _field[prev].view : VK_NULL_HANDLE,
                                             VK_NULL_HANDLE, VK_NULL_HANDLE };
    const VkImageView prepUavs[UavCount] = { _field[index].view, VK_NULL_HANDLE };
    UpdateSet(prepSlot, prepSrvs, prepUavs, WriteSlotConstants(prepSlot, &constants, sizeof(constants)));

    TileMaxConstants tileConstants {};
    tileConstants.FieldSize[0] = renderWidth;
    tileConstants.FieldSize[1] = renderHeight;

    const uint32_t tileSlot = TileMaxSlot(index);
    const VkImageView tileSrvs[SrvCount] = { _field[index].view, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                             VK_NULL_HANDLE };
    const VkImageView tileUavs[UavCount] = { _tile[index].view, VK_NULL_HANDLE };
    UpdateSet(tileSlot, tileSrvs, tileUavs, WriteSlotConstants(tileSlot, &tileConstants, sizeof(tileConstants)));

    const auto readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (InParams.velocityLayout != readLayout)
        Transition(InCmdBuffer, InParams.velocity, InParams.velocityFormat, InParams.velocityLayout, readLayout);

    if (InParams.depthLayout != readLayout && InParams.depth != InParams.velocity)
        Transition(InCmdBuffer, InParams.depth, InParams.depthFormat, InParams.depthLayout, readLayout);

    if (historyValid)
        Transition(InCmdBuffer, _field[prev], readLayout);

    Transition(InCmdBuffer, _field[index], VK_IMAGE_LAYOUT_GENERAL);
    Transition(InCmdBuffer, _tile[index], VK_IMAGE_LAYOUT_GENERAL);

    vkCmdBindPipeline(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipeline);
    vkCmdBindDescriptorSets(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[prepSlot], 0, nullptr);
    vkCmdDispatch(InCmdBuffer, (InParams.renderWidth + 7) / 8, (InParams.renderHeight + 7) / 8, 1);

    Transition(InCmdBuffer, _field[index], readLayout);

    const uint32_t activeTilesX = (InParams.renderWidth + TileSize - 1) / TileSize;
    const uint32_t activeTilesY = (InParams.renderHeight + TileSize - 1) / TileSize;

    vkCmdBindPipeline(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _tileMaxPipeline);
    vkCmdBindDescriptorSets(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[tileSlot], 0, nullptr);
    vkCmdDispatch(InCmdBuffer, activeTilesX, activeTilesY, 1);

    // Apply reads both field and tile from the present/composition queue
    Transition(InCmdBuffer, _tile[index], readLayout);

    if (InParams.depthLayout != readLayout && InParams.depth != InParams.velocity)
        Transition(InCmdBuffer, InParams.depth, InParams.depthFormat, readLayout, InParams.depthLayout);

    if (InParams.velocityLayout != readLayout)
        Transition(InCmdBuffer, InParams.velocity, InParams.velocityFormat, readLayout, InParams.velocityLayout);

    _fieldValid[index] = true;
    _fieldUVScale[index][0] = renderWidth / (float) InParams.depthWidth;
    _fieldUVScale[index][1] = renderHeight / (float) InParams.depthHeight;
    _renderSize[index][0] = renderWidth;
    _renderSize[index][1] = renderHeight;
    _tileCount[index][0] = activeTilesX;
    _tileCount[index][1] = activeTilesY;
    _lastPrepared = (int) index;

    return true;
}

bool MotionSmear_Vk::Apply(VkCommandBuffer InCmdBuffer, uint32_t InFrameIndex, const ApplyInputs& InParams)
{
    if (InCmdBuffer == VK_NULL_HANDLE || InParams.color == VK_NULL_HANDLE || InParams.output == VK_NULL_HANDLE ||
        InParams.width == 0 || InParams.height == 0)
    {
        return false;
    }

    if (!_init)
        return CopyToOutput(InCmdBuffer, InParams);

    std::lock_guard<std::mutex> lock(_mutex);

    const uint32_t index = InFrameIndex % FieldCount;
    const float strength = _controller.EffectiveStrength();
    const uint32_t debugView = DebugView();

    if (!_fieldValid[index] || _field[index].image == VK_NULL_HANDLE || _tile[index].image == VK_NULL_HANDLE ||
        (strength <= 0.001f && debugView == 0))
    {
        return CopyToOutput(InCmdBuffer, InParams);
    }

    const VkFormat colorViewFmt = ColorViewFormat(InParams.colorFormat);
    const VkFormat outViewFmt = ColorViewFormat(InParams.outputFormat);

    if (colorViewFmt == VK_FORMAT_UNDEFINED || outViewFmt == VK_FORMAT_UNDEFINED || !SupportsStorageWrite(outViewFmt))
        return CopyToOutput(InCmdBuffer, InParams);

    VkImageView colorView = ExternalView(InParams.color, colorViewFmt);
    if (colorView == VK_NULL_HANDLE)
        return CopyToOutput(InCmdBuffer, InParams);

    const VkImage oldMask = _uiMask.image;

    if (!EnsureImage(_outputBuffer, InParams.width, InParams.height, outViewFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, false) ||
        !EnsureImage(_uiMask, InParams.width, InParams.height, VK_FORMAT_R8_UNORM,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, false))
    {
        return CopyToOutput(InCmdBuffer, InParams);
    }

    if (oldMask != _uiMask.image)
        _uiMaskValid = false;

    if (_dummy.layout == VK_IMAGE_LAYOUT_UNDEFINED)
        Transition(InCmdBuffer, _dummy, VK_IMAGE_LAYOUT_GENERAL);

    VkImageView hudlessView = VK_NULL_HANDLE;
    bool hudlessUsable = false;

    if (!InParams.generated && InParams.hudless != VK_NULL_HANDLE && InParams.hudlessWidth == InParams.width &&
        InParams.hudlessHeight == InParams.height)
    {
        const VkFormat hudlessFmt = ColorViewFormat(InParams.hudlessFormat);
        hudlessView = InParams.hudlessView != VK_NULL_HANDLE && hudlessFmt == InParams.hudlessFormat
                          ? InParams.hudlessView
                          : ExternalView(InParams.hudless, hudlessFmt);
        hudlessUsable = hudlessView != VK_NULL_HANDLE;
    }

    const bool writeMask = hudlessUsable;
    const bool readMask = InParams.generated && _uiMaskValid;

    ApplyConstants constants {};
    constants.Flags = (writeMask ? ApplyFlagWriteUiMask : 0) | (readMask ? ApplyFlagReadUiMask : 0);
    FillApplyTuning(constants, (float) InParams.width, (float) InParams.height, _controller, InParams.frameId,
                    InParams.generated);
    constants.FieldUVScale[0] = _fieldUVScale[index][0];
    constants.FieldUVScale[1] = _fieldUVScale[index][1];
    constants.RenderSize[0] = _renderSize[index][0];
    constants.RenderSize[1] = _renderSize[index][1];
    constants.TileCount[0] = (float) _tileCount[index][0];
    constants.TileCount[1] = (float) _tileCount[index][1];

    const uint32_t slot = ApplySlot(index, InParams.generated);
    const VkImageView srvs[SrvCount] = { colorView, _field[index].view, hudlessUsable ? hudlessView : VK_NULL_HANDLE,
                                         readMask ? _uiMask.view : VK_NULL_HANDLE, _tile[index].view };
    const VkImageView uavs[UavCount] = { _outputBuffer.view, writeMask ? _uiMask.view : VK_NULL_HANDLE };
    UpdateSet(slot, srvs, uavs, WriteSlotConstants(slot, &constants, sizeof(constants)));

    const auto readLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    if (InParams.colorLayout != readLayout)
        Transition(InCmdBuffer, InParams.color, InParams.colorFormat, InParams.colorLayout, readLayout);

    if (hudlessUsable && InParams.hudlessLayout != readLayout)
        Transition(InCmdBuffer, InParams.hudless, InParams.hudlessFormat, InParams.hudlessLayout, readLayout);

    Transition(InCmdBuffer, _outputBuffer, VK_IMAGE_LAYOUT_GENERAL);

    if (writeMask)
        Transition(InCmdBuffer, _uiMask, VK_IMAGE_LAYOUT_GENERAL);
    else if (readMask)
        Transition(InCmdBuffer, _uiMask, readLayout);

    vkCmdBindPipeline(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _applyPipeline);
    vkCmdBindDescriptorSets(InCmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1, &_descriptorSets[slot],
                            0, nullptr);
    vkCmdDispatch(InCmdBuffer, (InParams.width + 7) / 8, (InParams.height + 7) / 8, 1);

    if (!InParams.generated)
        _uiMaskValid = writeMask;

    if (hudlessUsable && InParams.hudlessLayout != readLayout)
        Transition(InCmdBuffer, InParams.hudless, InParams.hudlessFormat, readLayout, InParams.hudlessLayout);

    if (InParams.colorLayout != readLayout)
        Transition(InCmdBuffer, InParams.color, InParams.colorFormat, readLayout, InParams.colorLayout);

    Transition(InCmdBuffer, _outputBuffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(InCmdBuffer, InParams.output, InParams.outputFormat, InParams.outputLayout,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkImageCopy region {};
    region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.extent = { InParams.width, InParams.height, 1 };

    vkCmdCopyImage(InCmdBuffer, _outputBuffer.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, InParams.output,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    Transition(InCmdBuffer, InParams.output, InParams.outputFormat, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               InParams.outputLayout);

    return true;
}

MotionSmear_Vk::MotionSmear_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice,
                               uint32_t InGameQueueFamily, uint32_t InPresentQueueFamily)
    : Shader_Vk(InName, InDevice, InPhysicalDevice)
{
    if (InDevice == VK_NULL_HANDLE || InPhysicalDevice == VK_NULL_HANDLE)
    {
        LOG_ERROR("InDevice or InPhysicalDevice is null!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    if (InGameQueueFamily != UINT32_MAX && InPresentQueueFamily != UINT32_MAX &&
        InGameQueueFamily != InPresentQueueFamily)
    {
        _queueFamilies[0] = InGameQueueFamily;
        _queueFamilies[1] = InPresentQueueFamily;
        _queueFamilyCount = 2;
    }

    _maxFramesInFlight = SlotCount;

    // Linear sampler in Shader_Vk::_textureSampler, point sampler here
    CreateSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    {
        VkSamplerCreateInfo samplerInfo {};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;

        if (vkCreateSampler(_device, &samplerInfo, nullptr, &_pointSampler) != VK_SUCCESS)
        {
            LOG_ERROR("[{0}] Failed to create point sampler", _name);
            return;
        }
    }

    if (_textureSampler == VK_NULL_HANDLE)
        return;

    CreateConstantBuffer(MaxConstantsSize);
    if (_constantBuffer == VK_NULL_HANDLE || _mappedConstantBuffer == nullptr)
        return;

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (uint32_t i = 0; i < SrvCount; i++)
        bindings.push_back(CreateBinding(SrvBase + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE));
    for (uint32_t i = 0; i < UavCount; i++)
        bindings.push_back(CreateBinding(UavBase + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
    for (uint32_t i = 0; i < SamplerCount; i++)
        bindings.push_back(CreateBinding(SamplerBase + i, VK_DESCRIPTOR_TYPE_SAMPLER));
    bindings.push_back(CreateBinding(UboBinding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));

    CreateLayouts(bindings);
    if (_descriptorSetLayout == VK_NULL_HANDLE || _pipelineLayout == VK_NULL_HANDLE)
        return;

    CreateDescriptorPool({ { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, SlotCount * SrvCount },
                           { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SlotCount * UavCount },
                           { VK_DESCRIPTOR_TYPE_SAMPLER, SlotCount * SamplerCount },
                           { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, SlotCount } },
                         SlotCount);

    if (_descriptorPool == VK_NULL_HANDLE)
        return;

    CreateDescriptorSets(_descriptorSetLayout, _descriptorPool, _descriptorSets);
    if (_descriptorSets.size() != SlotCount)
        return;

    if (!CreateImage(_dummy, 1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, true))
    {
        return;
    }

    std::vector<char> prepCode(MotionSmear_Prepare_spv, MotionSmear_Prepare_spv + sizeof(MotionSmear_Prepare_spv));
    std::vector<char> tileCode(MotionSmear_TileMax_spv, MotionSmear_TileMax_spv + sizeof(MotionSmear_TileMax_spv));
    std::vector<char> applyCode(MotionSmear_Apply_spv, MotionSmear_Apply_spv + sizeof(MotionSmear_Apply_spv));

    if (!CreateComputePipeline(_device, _pipelineLayout, &_pipeline, prepCode) ||
        !CreateComputePipeline(_device, _pipelineLayout, &_tileMaxPipeline, tileCode) ||
        !CreateComputePipeline(_device, _pipelineLayout, &_applyPipeline, applyCode))
    {
        LOG_ERROR("[{0}] Failed to create compute pipelines", _name);
        return;
    }

    _init = true;
}

MotionSmear_Vk::~MotionSmear_Vk()
{
    ClearStatus();

    for (uint32_t i = 0; i < FieldCount; i++)
    {
        ReleaseImage(_field[i]);
        ReleaseImage(_tile[i]);
    }

    ReleaseImage(_uiMask);
    ReleaseImage(_outputBuffer);
    ReleaseImage(_dummy);

    auto device = _device;
    auto tilePipe = _tileMaxPipeline;
    auto applyPipe = _applyPipeline;
    auto pointSampler = _pointSampler;
    auto views = std::move(_externalViews);

    _tileMaxPipeline = VK_NULL_HANDLE;
    _applyPipeline = VK_NULL_HANDLE;
    _pointSampler = VK_NULL_HANDLE;

    DeferredRelease::Enqueue(
        [device, tilePipe, applyPipe, pointSampler, views = std::move(views)]()
        {
            if (tilePipe != VK_NULL_HANDLE)
                vkDestroyPipeline(device, tilePipe, nullptr);
            if (applyPipe != VK_NULL_HANDLE)
                vkDestroyPipeline(device, applyPipe, nullptr);
            if (pointSampler != VK_NULL_HANDLE)
                vkDestroySampler(device, pointSampler, nullptr);
            for (const auto& [_, view] : views)
                vkDestroyImageView(device, view, nullptr);
        },
        (uint64_t) device);
}
