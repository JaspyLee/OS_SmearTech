#pragma once

#include "MotionSmear_Common.h"

#include <shaders/Shader_Vk.h>

#include <mutex>
#include <unordered_map>

// SmearTech motion smear for OptiFG (FSR FG output, Vulkan)
//
// Same pipeline as MotionSmear_Dx12:
//  Prepare: once per real frame on the FG prepare command buffer, render resolution.
//           Dilates + temporally smooths the game MVs, estimates interpolation confidence, then reduces the
//           motion into 32px tiles.
//  Apply:   in the FSR FG present callback, output resolution. Smears into an internal storage image and copies it
//           to the swapchain buffer. Always writes the output, a plain copy when there is nothing to do.
class MotionSmear_Vk : public Shader_Vk
{
  public:
    static constexpr uint32_t FieldCount = MotionSmear::FieldCount;

    struct PrepareInputs
    {
        VkImage velocity = VK_NULL_HANDLE;
        VkImageView velocityView = VK_NULL_HANDLE; // optional, created and cached when null
        VkFormat velocityFormat = VK_FORMAT_UNDEFINED;
        VkImageLayout velocityLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t velocityWidth = 0;
        uint32_t velocityHeight = 0;

        VkImage depth = VK_NULL_HANDLE;
        VkImageView depthView = VK_NULL_HANDLE;
        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        VkImageLayout depthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t depthWidth = 0;
        uint32_t depthHeight = 0;

        uint32_t renderWidth = 0;
        uint32_t renderHeight = 0;
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;

        float mvScaleX = 1.0f;
        float mvScaleY = 1.0f;
        bool displayResMVs = false;
        bool invertedDepth = false;
        bool reset = false; // camera cut, no smear for this frame
        float frameTimeMs = 0.0f;
    };

    struct ApplyInputs
    {
        VkImage color = VK_NULL_HANDLE; // FG output or real frame
        VkFormat colorFormat = VK_FORMAT_UNDEFINED;
        VkImageLayout colorLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage output = VK_NULL_HANDLE; // swapchain buffer or FFX composition output
        VkFormat outputFormat = VK_FORMAT_UNDEFINED;
        VkImageLayout outputLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkImage hudless = VK_NULL_HANDLE; // optional, real frames only, enables UI protection
        VkImageView hudlessView = VK_NULL_HANDLE;
        VkFormat hudlessFormat = VK_FORMAT_UNDEFINED;
        VkImageLayout hudlessLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t hudlessWidth = 0;
        uint32_t hudlessHeight = 0;

        uint32_t width = 0;
        uint32_t height = 0;
        bool generated = false;
        uint64_t frameId = 0;
    };

    bool Prepare(VkCommandBuffer InCmdBuffer, uint32_t InFrameIndex, const PrepareInputs& InParams);
    bool Apply(VkCommandBuffer InCmdBuffer, uint32_t InFrameIndex, const ApplyInputs& InParams);

    // Plain color -> output copy, for presents without a usable smear
    static bool CopyToOutput(VkCommandBuffer InCmdBuffer, const ApplyInputs& InParams);

    MotionSmear_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice,
                   uint32_t InGameQueueFamily = UINT32_MAX, uint32_t InPresentQueueFamily = UINT32_MAX);
    ~MotionSmear_Vk();

  private:
    using PrepareConstants = MotionSmear::PrepareConstants;
    using TileMaxConstants = MotionSmear::TileMaxConstants;
    using ApplyConstants = MotionSmear::ApplyConstants;

    static constexpr uint32_t TileSize = MotionSmear::TileSize;

    // Matches the -fvk-*-shift flags in build_shaders.py:
    //  0..4: t0..t4 (SAMPLED_IMAGE), 5..6: u0..u1 (STORAGE_IMAGE), 7..8: s0..s1 (SAMPLER), 9: b0 (UNIFORM_BUFFER)
    static constexpr uint32_t SrvBase = 0;
    static constexpr uint32_t SrvCount = 5;
    static constexpr uint32_t UavBase = 5;
    static constexpr uint32_t UavCount = 2;
    static constexpr uint32_t SamplerBase = 7;
    static constexpr uint32_t SamplerCount = 2;
    static constexpr uint32_t UboBinding = 9;

    // One descriptor set and constant buffer slot per (pass, frame index) so prepare and apply never collide
    static constexpr uint32_t PrepareSlot(uint32_t index) { return index; }
    static constexpr uint32_t TileMaxSlot(uint32_t index) { return FieldCount + index; }
    static constexpr uint32_t ApplySlot(uint32_t index, bool generated)
    {
        return FieldCount * 2 + index * 2 + (generated ? 1 : 0);
    }
    static constexpr uint32_t SlotCount = FieldCount * 4;

    struct Image
    {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    std::mutex _mutex; // prepare and apply run on different threads

    uint32_t _queueFamilies[2] { UINT32_MAX, UINT32_MAX };
    uint32_t _queueFamilyCount = 0;

    VkPipeline _tileMaxPipeline = VK_NULL_HANDLE;
    VkPipeline _applyPipeline = VK_NULL_HANDLE;
    VkSampler _pointSampler = VK_NULL_HANDLE; // _textureSampler from Shader_Vk is the linear one

    Image _dummy; // 1x1 image bound to unused descriptor slots
    Image _field[FieldCount];
    Image _tile[FieldCount];
    bool _fieldValid[FieldCount] {};
    float _fieldUVScale[FieldCount][2] {};
    float _renderSize[FieldCount][2] {};
    uint32_t _tileCount[FieldCount][2] {};
    int _lastPrepared = -1;

    Image _uiMask;
    bool _uiMaskValid = false;
    Image _outputBuffer;

    // Views created for external images (swapchain / replacement / interpolation / depth / velocity)
    std::unordered_map<uint64_t, VkImageView> _externalViews;

    VkFormat _storageCheckedFormat = VK_FORMAT_UNDEFINED;
    bool _storageCheckedResult = false;

    MotionSmearController _controller;

    bool CreateImage(Image& OutImage, uint32_t InWidth, uint32_t InHeight, VkFormat InFormat, VkImageUsageFlags InUsage,
                     bool InSharedQueues);
    bool EnsureImage(Image& InImage, uint32_t InWidth, uint32_t InHeight, VkFormat InFormat, VkImageUsageFlags InUsage,
                     bool InSharedQueues);
    void ReleaseImage(Image& InImage);

    bool SupportsStorageWrite(VkFormat InFormat);
    VkImageView ExternalView(VkImage InImage, VkFormat InFormat);

    VkDescriptorBufferInfo WriteSlotConstants(uint32_t InSlot, const void* InData, VkDeviceSize InSize);
    void UpdateSet(uint32_t InSlot, const VkImageView InSrvs[SrvCount], const VkImageView InUavs[UavCount],
                   const VkDescriptorBufferInfo& InUbo);

    static bool IsDepthFormat(VkFormat InFormat);
    static VkImageAspectFlags AspectFor(VkFormat InFormat);
    static VkFormat ColorViewFormat(VkFormat InFormat);

    static void Transition(VkCommandBuffer InCmdBuffer, VkImage InImage, VkFormat InFormat, VkImageLayout InOldLayout,
                           VkImageLayout InNewLayout);
    static void Transition(VkCommandBuffer InCmdBuffer, Image& InImage, VkImageLayout InNewLayout);
};
