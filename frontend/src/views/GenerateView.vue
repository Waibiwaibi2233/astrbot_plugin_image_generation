<template>
  <div class="generate-grid">
    <section class="stat-card panel-card generate-form-panel">
      <div class="card-head">
        <div>
          <div class="eyebrow-label">{{ t("form.eyebrow", "Create") }}</div>
          <h2 class="section-title">{{ t("form.title", "创建生图任务") }}</h2>
        </div>
        <v-btn
          color="primary"
          variant="flat"
          rounded="lg"
          prepend-icon="$send"
          :loading="submitting"
          :disabled="!canSubmit"
          @click="submit"
        >
          {{ submitting ? t("submitting", "提交中...") : t("submit", "开始生成") }}
        </v-btn>
      </div>

      <div class="form-stack">
        <ConfigField :label="t('form.prompt', '提示词')">
          <v-textarea
            v-model="form.prompt"
            :placeholder="t('form.promptPlaceholder', '描述你想生成的画面，也可以只选择预设或人设。')"
            rows="6"
            auto-grow
            variant="outlined"
            hide-details
          />
        </ConfigField>

        <div class="params-grid">
          <ConfigField
            :label="t('form.model', '模型')"
            :description="modelHint"
            class="params-grid__model"
          >
            <v-select
              v-model="form.model"
              :items="modelOptions"
              placeholder="选择生图模型"
              variant="outlined"
              density="comfortable"
              prepend-inner-icon="$image"
              hide-details
            />
          </ConfigField>

          <ConfigField :label="t('form.imageCount', '生成数量')">
            <v-text-field
              v-model.number="form.imageCount"
              type="number"
              :min="1"
              :max="maxImageCount"
              variant="outlined"
              density="comfortable"
              hide-details
            />
          </ConfigField>

          <ConfigField
            :label="t('form.aspectRatio', '宽高比')"
            :disabled="!supportsAspectRatio"
          >
            <v-select
              v-model="form.aspectRatio"
              :items="aspectRatioOptions"
              :disabled="!supportsAspectRatio"
              variant="outlined"
              density="comfortable"
              hide-details
            />
          </ConfigField>

          <ConfigField
            :label="t('form.resolution', '分辨率')"
            :disabled="!supportsResolution"
          >
            <v-select
              v-model="form.resolution"
              :items="resolutionOptions"
              :disabled="!supportsResolution"
              variant="outlined"
              density="comfortable"
              hide-details
            />
            <template v-if="form.resolution === CUSTOM_RESOLUTION">
              <div class="custom-resolution-row">
                <v-text-field
                  v-model="form.customWidth"
                  type="number"
                  min="64"
                  max="1600"
                  step="64"
                  :label="t('form.customWidth', '宽度（px）')"
                  :disabled="!supportsResolution"
                  variant="outlined"
                  density="comfortable"
                  hide-details
                />
                <v-text-field
                  v-model="form.customHeight"
                  type="number"
                  min="64"
                  max="1600"
                  step="64"
                  :label="t('form.customHeight', '高度（px）')"
                  :disabled="!supportsResolution"
                  variant="outlined"
                  density="comfortable"
                  hide-details
                />
              </div>
              <div class="field-hint custom-resolution-hint">
                {{ t("form.customResolutionHint", "NovelAI：宽高 64–1600、64 的倍数，总像素 ≤ 1048576；按接口规格校验，最终以服务端为准。") }}
              </div>
              <div v-if="customResolutionError" class="custom-resolution-error">
                {{ customResolutionError }}
              </div>
            </template>
          </ConfigField>
        </div>

        <div v-if="supportsPreciseReference" class="reference-mode-row">
          <ConfigField
            label="参考方式（仅 NAI）"
            description="自动：有参考图时默认用精准参考（Character，仅角色身份与外貌，不锁定画风与服装）；只有明确选择图生图才走 img2img。"
          >
            <v-select
              v-model="form.referenceMode"
              :items="referenceModeOptions"
              variant="outlined"
              density="comfortable"
              hide-details
            />
          </ConfigField>
        </div>

        <div class="tags-grid">
          <div>
            <div class="field-label">
              <span>{{ t("form.presets", "预设") }}</span>
              <span class="field-hint">{{ t("form.optional", "可选") }}</span>
            </div>
            <div v-if="!presets.length" class="field-empty">
              {{ t("form.noPresets", "暂无预设") }}
            </div>
            <div v-else class="tag-pills">
              <button
                v-for="preset in presets"
                :key="preset.name"
                type="button"
                class="tag-pill"
                :class="{ 'tag-pill--active': selectedPresets.includes(preset.name) }"
                :title="preset.summary"
                @click="toggleSelection(selectedPresets, preset.name)"
              >
                <span>{{ preset.name }}</span>
              </button>
            </div>
          </div>

          <div>
            <div class="field-label">
              <span>{{ t("form.personas", "人设") }}</span>
              <span class="field-hint">{{ t("form.optional", "可选") }}</span>
            </div>
            <div v-if="!personas.length" class="field-empty">
              {{ t("form.noPersonas", "暂无人设") }}
            </div>
            <div v-else class="tag-pills">
              <button
                v-for="persona in personas"
                :key="persona.name"
                type="button"
                class="tag-pill"
                :class="{ 'tag-pill--active': selectedPersonas.includes(persona.name) }"
                :title="persona.summary"
                @click="toggleSelection(selectedPersonas, persona.name)"
              >
                <v-icon v-if="persona.has_image" icon="$image" size="14" />
                <span>{{ persona.name }}</span>
              </button>
            </div>
          </div>
        </div>

        <div class="reference-section">
          <v-file-input
            v-model="pendingFiles"
            :label="t('form.referenceImages', '参考图')"
            :hint="referenceHint"
            :disabled="!supportsImageToImage || uploading"
            :loading="uploading"
            accept="image/*"
            multiple
            chips
            show-size
            variant="outlined"
            density="comfortable"
            persistent-hint
            prepend-icon=""
            prepend-inner-icon="$image"
            @update:model-value="handleFiles"
          />

          <div v-if="uploads.length" class="reference-grid">
            <div
              v-for="upload in uploads"
              :key="upload.token"
              class="reference-item"
            >
              <div
                class="thumb reference-thumb"
                :title="t('form.openReference', '点击查看大图')"
                @click="openReference(upload)"
              >
                <img
                  v-if="upload.preview_url"
                  :src="upload.preview_url"
                  :alt="upload.filename"
                />
                <v-icon v-else icon="$image" size="18" />
                <v-btn
                  class="reference-remove"
                  icon="$close"
                  size="x-small"
                  color="surface"
                  variant="flat"
                  :title="t('form.removeReference', '移除参考图')"
                  @click.stop="removeUpload(upload.token)"
                />
              </div>
              <div class="reference-name" :title="upload.filename">
                {{ upload.filename }}
              </div>
              <div class="field-hint">{{ formatBytes(upload.size) }}</div>
            </div>
          </div>

          <div v-if="uploads.length" class="reference-count">
            {{
              t("form.referenceCount", "已选择 {count} 张参考图", {
                count: uploads.length,
              })
            }}
          </div>
        </div>

        <div
          v-if="supportsOutfitReference"
          class="reference-section outfit-reference-section"
        >
          <v-file-input
            v-model="outfitPendingFiles"
            label="服装参考（Outfit Reference，仅 NAI）"
            hint="可选：只参考图里的服装，与上面的普通参考图分开；强度范围 1.0–1.5。"
            :disabled="!supportsImageToImage || uploadingOutfit"
            :loading="uploadingOutfit"
            accept="image/*"
            multiple
            chips
            show-size
            variant="outlined"
            density="comfortable"
            persistent-hint
            prepend-icon=""
            prepend-inner-icon="$image"
            @update:model-value="handleOutfitFiles"
          />

          <ConfigField
            :label="`服装参考强度：${Number(form.outfitReferenceStrength).toFixed(1)}`"
            description="Outfit Reference 强度范围 1.0–1.5，默认 1.0。"
          >
            <v-slider
              v-model="form.outfitReferenceStrength"
              :min="1"
              :max="1.5"
              :step="0.1"
              show-ticks="always"
              tick-size="3"
              color="primary"
              hide-details
            />
          </ConfigField>

          <div v-if="outfitUploads.length" class="reference-grid">
            <div
              v-for="upload in outfitUploads"
              :key="upload.token"
              class="reference-item"
            >
              <div
                class="thumb reference-thumb"
                title="点击查看大图"
                @click="openReference(upload)"
              >
                <img
                  v-if="upload.preview_url"
                  :src="upload.preview_url"
                  :alt="upload.filename"
                />
                <v-icon v-else icon="$image" size="18" />
                <v-btn
                  class="reference-remove"
                  icon="$close"
                  size="x-small"
                  color="surface"
                  variant="flat"
                  title="移除服装参考图"
                  @click.stop="removeOutfitUpload(upload.token)"
                />
              </div>
              <div class="reference-name" :title="upload.filename">
                {{ upload.filename }}
              </div>
              <div class="field-hint">{{ formatBytes(upload.size) }}</div>
            </div>
          </div>

          <div v-if="outfitUploads.length" class="reference-count">
            已选择 {{ outfitUploads.length }} 张服装参考图
          </div>
        </div>
      </div>
    </section>

    <div class="generate-queue-slot">
      <section class="stat-card panel-card generate-queue-panel">
        <div class="card-head compact">
          <div class="queue-title-wrap">
            <div class="section-title">{{ t("form.resultTitle", "本次生成") }}</div>
            <span v-if="results.length" class="queue-count-pill">
              {{ results.length }}
            </span>
          </div>
          <v-btn
            v-if="results.length"
            variant="text"
            size="small"
            @click="clearResults"
          >
            {{ t("form.clearResult", "关闭结果") }}
          </v-btn>
        </div>

        <div v-if="!results.length" class="result-empty">
          <span class="result-empty__icon">
            <v-icon icon="$images" size="24" />
          </span>
          <div class="result-empty__title">
            {{ t("form.resultEmptyTitle", "提交后在此查看结果") }}
          </div>
          <div class="result-empty__desc">
            {{
              t(
                "form.resultEmptyDescription",
                "生成进度、错误信息和图片结果会显示在这里，无需离开当前页面。",
              )
            }}
          </div>
        </div>

        <div v-else class="result-list stats-scroll">
          <div v-for="task in results" :key="task.task_id" class="result-task">
            <div class="result-task__head">
              <div class="result-task__meta">
                <span
                  class="status-badge"
                  :style="{ color: statusCssColor(task.status) }"
                >
                  <span
                    class="status-dot"
                    :style="{ background: statusCssColor(task.status) }"
                  />
                  {{ statusLabel(task.status) }}
                </span>
                <span class="result-task__model">{{ task.model || "--" }}</span>
              </div>
              <div class="result-task__actions">
                <v-btn
                  v-if="task.active"
                  icon="$stop"
                  size="x-small"
                  variant="text"
                  color="error"
                  @click="cancelTask(task.task_id)"
                />
                <v-btn
                  icon="$openInNew"
                  size="x-small"
                  variant="text"
                  :title="t('form.openTask', '在任务页查看')"
                  @click="emit('openTask', task.task_id)"
                />
              </div>
            </div>

            <div class="prompt-clamp result-task__prompt">
              {{ task.prompt_summary || task.prompt || "--" }}
            </div>

            <v-progress-linear
              v-if="task.active"
              :model-value="task.progress_percent || 0"
              color="primary"
              height="5"
              rounded
              class="mb-2"
            />
            <div class="mono result-task__stats">
              {{ task.current_index || 0 }} / {{ task.requested_count || 1 }}
              · {{ formatDuration(task.duration_seconds) }}
            </div>

            <v-alert
              v-if="task.error"
              type="error"
              variant="tonal"
              density="compact"
              rounded="lg"
              class="mb-3"
              :text="task.error"
            />

            <div v-if="task.result_images?.length" class="result-grid">
              <div
                v-for="image in task.result_images"
                :key="image.index"
                class="thumb result-thumb"
                @click="openImage(task, image)"
              >
                <img
                  v-if="previewSrc(task.task_id, image.index)"
                  :src="previewSrc(task.task_id, image.index)"
                  alt=""
                />
                <v-progress-circular v-else indeterminate size="16" />
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>

  <ImageLightbox
    v-model="lightbox.open"
    :src="lightbox.src"
    :title="lightbox.title"
    :download-endpoint="lightbox.downloadEndpoint"
    :download-text="t('detail.download', '下载图片')"
    :close-text="t('lightbox.close', '关闭')"
    :empty-text="t('detail.previewUnavailable', '暂无预览')"
    @download="downloadLightbox"
  />
</template>

<script setup>
import {
  computed,
  inject,
  onBeforeUnmount,
  onMounted,
  reactive,
  ref,
  watch,
} from "vue";
import { apiGet, apiPost, downloadFile, uploadFile } from "../api";
import ConfigField from "../components/config/ConfigField.vue";
import { t } from "../i18n";
import {
  ASPECT_RATIOS,
  RESOLUTIONS,
  formatBytes,
  formatDuration,
  statusCssColor,
  statusLabel,
} from "../utils";
import { previewKey, usePreview } from "../usePreview";
import ImageLightbox from "../components/ImageLightbox.vue";

const props = defineProps({
  pluginState: { type: Object, default: null },
  refreshKey: { type: Number, default: 0 },
});

const emit = defineEmits(["openTask"]);
const notify = inject("notify", () => {});
const { cache, loadPreview } = usePreview();

const form = reactive({
  prompt: "",
  model: "",
  imageCount: 1,
  aspectRatio: "",
  resolution: "",
  customWidth: "",
  customHeight: "",
  referenceMode: "auto",
  outfitReferenceStrength: 1,
});

const CUSTOM_RESOLUTION = "__custom__";
const GENERIC_RESOLUTION_TIERS = new Set(["1K", "1.5K", "2K", "4K"]);
const RESOLUTION_TITLES = {
  "832×1216": "竖图 832×1216",
  "1216×832": "横图 1216×832",
  "1024×1024": "方图 1024×1024",
  "512×768": "小图 512×768",
  "768×512": "横向小图 768×512",
};

const selectedPresets = ref([]);
const selectedPersonas = ref([]);
const pendingFiles = ref([]);
const uploads = ref([]);
const uploading = ref(false);
const outfitPendingFiles = ref([]);
const outfitUploads = ref([]);
const uploadingOutfit = ref(false);
const submitting = ref(false);
const results = ref([]);
const lightbox = reactive({
  open: false,
  src: "",
  title: "",
  downloadEndpoint: "",
  filename: "",
});

let pollTimer = null;
let formInitialized = false;

const presets = computed(() => props.pluginState?.presets || []);
const personas = computed(() => props.pluginState?.personas || []);
const maxImageCount = computed(() => props.pluginState?.max_image_count || 8);
// Capability flags follow the model picked in the form; the active model only
// acts as the fallback while the model list is unavailable.
const selectedModelCapabilities = computed(
  () =>
    (props.pluginState?.model_capabilities || {})[form.model] ||
    props.pluginState,
);
const supportsAspectRatio = computed(
  () => selectedModelCapabilities.value?.supports_aspect_ratio !== false,
);
const supportsResolution = computed(
  () => selectedModelCapabilities.value?.supports_resolution !== false,
);
const supportsCustomResolution = computed(
  () =>
    selectedModelCapabilities.value?.supports_custom_resolution === true,
);
const supportsPreciseReference = computed(
  () =>
    selectedModelCapabilities.value?.supports_precise_reference === true,
);
const supportsOutfitReference = computed(
  () => selectedModelCapabilities.value?.supports_outfit_reference === true,
);
const supportsImageToImage = computed(
  () => selectedModelCapabilities.value?.supports_image_to_image !== false,
);

const modelOptions = computed(() =>
  (props.pluginState?.available_models || []).map((model) => ({
    title: model,
    value: model,
  })),
);

const modelHint = computed(() =>
  modelOptions.value.length ? "" : t("form.noModels", "使用当前配置模型"),
);

const automaticSize = computed(() => ({
  title: t("form.automaticSize", "自动（预设优先）"),
  value: "",
}));

const aspectRatioOptions = computed(() => [
  automaticSize.value,
  ...ASPECT_RATIOS.map((value) => ({
    title: value === "不指定" ? t("form.unspecified", "不指定") : value,
    value,
  })),
]);

const resolutionOptions = computed(() => {
  const values = RESOLUTIONS.filter(
    (value) =>
      !supportsCustomResolution.value ||
      !GENERIC_RESOLUTION_TIERS.has(value),
  );
  const options = [
    automaticSize.value,
    ...values.map((value) => ({
      title:
        value === "不指定"
          ? t("form.unspecified", "不指定")
          : RESOLUTION_TITLES[value] || value,
      value,
    })),
  ];
  if (supportsCustomResolution.value) {
    options.push({
      title: t("form.customResolution", "自定义宽高…"),
      value: CUSTOM_RESOLUTION,
    });
  }
  return options;
});

const referenceModeOptions = computed(() => [
  {
    title: t("form.referenceModeAuto", "自动（有参考图时用 Character 精准参考）"),
    value: "auto",
  },
  {
    title: t("form.referenceModePrecise", "精准参考（Character，角色身份与外貌）"),
    value: "precise",
  },
  {
    title: t("form.referenceModeImg2img", "图生图（img2img）"),
    value: "img2img",
  },
]);

const customResolutionError = computed(() => {
  if (form.resolution !== CUSTOM_RESOLUTION) {
    return "";
  }
  const width = Number(form.customWidth);
  const height = Number(form.customHeight);
  if (
    !String(form.customWidth).trim() ||
    !String(form.customHeight).trim() ||
    !Number.isInteger(width) ||
    !Number.isInteger(height)
  ) {
    return t("form.customResolutionRequired", "请填写整数宽度和高度");
  }
  if (width < 64 || height < 64 || width > 1600 || height > 1600) {
    return t(
      "form.customResolutionRange",
      "宽高必须在 64–1600 像素之间",
    );
  }
  if (width % 64 !== 0 || height % 64 !== 0) {
    return t("form.customResolutionMultiple", "宽高必须是 64 的倍数");
  }
  if (width * height > 1048576) {
    return t(
      "form.customResolutionPixels",
      "总像素不能超过 1048576",
    );
  }
  return "";
});

const effectiveResolution = computed(() => {
  if (form.resolution === CUSTOM_RESOLUTION) {
    if (customResolutionError.value) {
      return "";
    }
    return `${Number(form.customWidth)}×${Number(form.customHeight)}`;
  }
  return form.resolution || "";
});

const referenceHint = computed(() =>
  supportsImageToImage.value
    ? t("form.referenceHint", "支持 jpg/png/webp/gif/heic/heif，按配置限制大小。")
    : t("form.referenceUnsupported", "当前适配器未声明图生图能力。"),
);

const canSubmit = computed(
  () =>
    !submitting.value &&
    !uploading.value &&
    !uploadingOutfit.value &&
    !customResolutionError.value &&
    (form.prompt.trim().length > 0 ||
      selectedPresets.value.length > 0 ||
      selectedPersonas.value.length > 0),
);

const previewSrc = (taskId, index) =>
  cache[previewKey(taskId, index)]?.data_url || "";

function toggleSelection(list, name) {
  const idx = list.indexOf(name);
  if (idx >= 0) {
    list.splice(idx, 1);
  } else {
    list.push(name);
  }
}

async function handleFiles(files) {
  const list = Array.isArray(files) ? files : files ? [files] : [];
  if (!list.length) {
    return;
  }
  uploading.value = true;
  try {
    for (const file of list) {
      const upload = await uploadFile("page/reference/upload", file);
      // Keep a local object URL so the uploaded image can be previewed before
      // the task is submitted; released again when the entry goes away.
      uploads.value.push({ ...upload, preview_url: URL.createObjectURL(file) });
    }
    notify(t("message.uploaded", "参考图已上传"));
  } catch (error) {
    notify(error?.message || t("error.generic", "操作失败"), "error");
  } finally {
    uploading.value = false;
    pendingFiles.value = [];
  }
}

function releaseUploadPreviews(items) {
  for (const item of items) {
    if (item?.preview_url) {
      URL.revokeObjectURL(item.preview_url);
    }
  }
}

function removeUpload(token) {
  releaseUploadPreviews(
    uploads.value.filter((item) => item.token === token),
  );
  uploads.value = uploads.value.filter((item) => item.token !== token);
}

async function handleOutfitFiles(files) {
  const list = Array.isArray(files) ? files : files ? [files] : [];
  if (!list.length) {
    return;
  }
  uploadingOutfit.value = true;
  try {
    for (const file of list) {
      const upload = await uploadFile("page/reference/upload", file);
      outfitUploads.value.push({
        ...upload,
        preview_url: URL.createObjectURL(file),
      });
    }
    notify("服装参考图已上传");
  } catch (error) {
    notify(error?.message || t("error.generic", "操作失败"), "error");
  } finally {
    uploadingOutfit.value = false;
    outfitPendingFiles.value = [];
  }
}

function removeOutfitUpload(token) {
  releaseUploadPreviews(
    outfitUploads.value.filter((item) => item.token === token),
  );
  outfitUploads.value = outfitUploads.value.filter(
    (item) => item.token !== token,
  );
}

async function submit() {
  if (!canSubmit.value) {
    return;
  }
  submitting.value = true;
  try {
    const result = await apiPost("page/generate", {
      prompt: form.prompt.trim(),
      model: form.model || "",
      image_count: form.imageCount || 1,
      aspect_ratio: form.aspectRatio || undefined,
      resolution: effectiveResolution.value || undefined,
      reference_mode: supportsPreciseReference.value
        ? form.referenceMode
        : undefined,
      outfit_reference_tokens: supportsOutfitReference.value
        ? outfitUploads.value.map((item) => item.token)
        : undefined,
      outfit_reference_strength: supportsOutfitReference.value
        ? Number(form.outfitReferenceStrength)
        : undefined,
      presets: selectedPresets.value,
      personas: selectedPersonas.value,
      reference_tokens: uploads.value.map((item) => item.token),
    });
    const task =
      result.task ||
      (result.task_id ? { task_id: result.task_id, active: true } : null);
    if (task) {
      results.value = [
        task,
        ...results.value.filter((item) => item.task_id !== task.task_id),
      ];
      loadTaskPreviews(task);
      startPolling();
    }
    notify(t("message.taskSubmitted", "任务已提交"));
    form.prompt = "";
    releaseUploadPreviews(uploads.value);
    uploads.value = [];
    releaseUploadPreviews(outfitUploads.value);
    outfitUploads.value = [];
    selectedPresets.value = [];
    selectedPersonas.value = [];
  } catch (error) {
    notify(error?.message || t("error.generic", "操作失败"), "error");
  } finally {
    submitting.value = false;
  }
}

function loadTaskPreviews(task) {
  for (const image of task?.result_images || []) {
    loadPreview(task.task_id, image.index);
  }
}

async function refreshResults() {
  const active = results.value.filter((task) => task.active);
  if (!active.length) {
    stopPolling();
    return;
  }
  await Promise.all(
    active.map(async (task) => {
      try {
        const result = await apiGet(
          `page/tasks/${encodeURIComponent(task.task_id)}`,
        );
        const index = results.value.findIndex(
          (item) => item.task_id === task.task_id,
        );
        if (index >= 0 && result?.task) {
          results.value[index] = result.task;
          loadTaskPreviews(result.task);
        }
      } catch {
        // Keep the previous snapshot on transient failures.
      }
    }),
  );
  if (!results.value.some((task) => task.active)) {
    stopPolling();
  }
}

function startPolling() {
  if (pollTimer) {
    return;
  }
  pollTimer = window.setInterval(refreshResults, 3000);
}

function stopPolling() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function cancelTask(taskId) {
  try {
    await apiPost(`page/tasks/${encodeURIComponent(taskId)}/cancel`, {});
    notify(t("message.cancelled", "已请求取消任务"));
    await refreshResults();
  } catch (error) {
    notify(error?.message || t("error.generic", "操作失败"), "error");
  }
}

function clearResults() {
  results.value = [];
  stopPolling();
}

async function openImage(task, image) {
  lightbox.title = `${task.task_id} #${image.index}`;
  lightbox.downloadEndpoint = image.download_endpoint;
  lightbox.filename = image.filename || "image.png";
  lightbox.src = previewSrc(task.task_id, image.index);
  lightbox.open = true;
  const preview = await loadPreview(task.task_id, image.index, {
    priority: true,
  });
  if (preview?.data_url) {
    lightbox.src = preview.data_url;
  }
}

function openReference(upload) {
  lightbox.title = upload.filename || t("form.referenceImages", "参考图");
  lightbox.downloadEndpoint = "";
  lightbox.filename = "";
  lightbox.src = upload.preview_url || "";
  lightbox.open = true;
}

function downloadLightbox() {
  if (lightbox.downloadEndpoint) {
    downloadFile(lightbox.downloadEndpoint, lightbox.filename);
  }
}

watch(
  () => props.refreshKey,
  async () => {
    if (results.value.some((task) => task.active)) {
      await refreshResults();
    }
  },
);

watch(
  () => props.pluginState,
  (state) => {
    if (!state || formInitialized) {
      return;
    }
    formInitialized = true;
    form.model = state.current_model || "";
    form.imageCount = Math.min(
      Math.max(1, state.default_image_count || 1),
      state.max_image_count || 8,
    );
  },
  { immediate: true },
);

watch(supportsCustomResolution, (supported) => {
  if (supported && GENERIC_RESOLUTION_TIERS.has(form.resolution)) {
    form.resolution = "";
  }
  if (!supported && form.resolution === CUSTOM_RESOLUTION) {
    form.resolution = "";
  }
});

onMounted(() => {
  if (results.value.some((task) => task.active)) {
    startPolling();
  }
});

onBeforeUnmount(() => {
  stopPolling();
  releaseUploadPreviews(uploads.value);
  releaseUploadPreviews(outfitUploads.value);
});
</script>

<style scoped>
.generate-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.38fr) minmax(0, 0.92fr);
  gap: 20px;
  align-items: stretch;
}

.generate-form-panel {
  min-width: 0;
}

.generate-queue-slot {
  position: relative;
  min-width: 0;
  min-height: 0;
}

.generate-queue-panel {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.queue-title-wrap {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.queue-count-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 22px;
  height: 22px;
  padding: 0 7px;
  border-radius: 999px;
  background: var(--stats-soft);
  color: rgb(var(--v-theme-primary));
  font-size: 12px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.result-list {
  flex: 1 1 0;
  min-height: 0;
  overflow-y: auto;
  padding-right: 6px;
}

.eyebrow-label {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--stats-subtle);
  margin-bottom: 2px;
}

.form-stack {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.params-grid {
  display: grid;
  grid-template-columns: minmax(0, 2fr) repeat(3, minmax(0, 1fr));
  gap: 12px;
  align-items: start;
}

.tags-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  padding-top: 16px;
  border-top: 1px solid var(--stats-border);
}

.field-label {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
  font-size: 13px;
  font-weight: 600;
  color: var(--stats-text);
}

.field-hint {
  font-size: 12px;
  font-weight: 400;
  color: var(--stats-subtle);
}

.field-empty {
  font-size: 13px;
  color: var(--stats-subtle);
}

.tag-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.tag-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 30px;
  padding: 0 12px;
  border-radius: var(--astrbot-radius-pill);
  border: 1px solid var(--stats-border);
  background: transparent;
  color: var(--stats-muted);
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  transition:
    background-color 0.16s ease,
    border-color 0.16s ease,
    color 0.16s ease;
}

.tag-pill:hover {
  border-color: var(--stats-border-strong);
  color: var(--stats-text);
}

.tag-pill--active {
  background: var(--stats-soft);
  border-color: rgba(var(--v-theme-primary), 0.35);
  color: rgb(var(--v-theme-primary));
  font-weight: 600;
}

.reference-section {
  padding-top: 16px;
  border-top: 1px solid var(--stats-border);
}

.reference-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(88px, 1fr));
  gap: 12px;
  margin-top: 12px;
}

.reference-item {
  min-width: 0;
}

.reference-thumb {
  border: 1px solid var(--stats-border);
}

.reference-remove {
  position: absolute;
  top: 4px;
  right: 4px;
  opacity: 0.9;
}

.reference-name {
  margin-top: 6px;
  font-size: 12px;
  color: var(--stats-text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.reference-count {
  margin-top: 10px;
  font-size: 12px;
  color: var(--stats-subtle);
}

.result-empty {
  flex: 1 1 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 24px 16px;
}

.result-empty__icon {
  display: grid;
  place-items: center;
  width: 48px;
  height: 48px;
  border-radius: 14px;
  background: var(--stats-soft);
  color: rgb(var(--v-theme-primary));
  margin-bottom: 4px;
}

.result-empty__title {
  font-size: 15px;
  font-weight: 600;
  color: var(--stats-text);
}

.result-empty__desc {
  max-width: 300px;
  text-align: center;
  font-size: 13px;
  line-height: 1.55;
  color: var(--stats-muted);
}

.result-task + .result-task {
  margin-top: 20px;
  padding-top: 20px;
  border-top: 1px solid var(--stats-border);
}

.result-task__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.result-task__meta {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}

.status-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: var(--astrbot-radius-pill);
  background: rgba(var(--v-theme-on-surface), 0.05);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  flex: none;
}

.result-task__model {
  font-size: 12.5px;
  color: var(--stats-muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.result-task__actions {
  display: flex;
  align-items: center;
  gap: 2px;
  flex: none;
}

.result-task__prompt {
  font-size: 13px;
  line-height: 1.55;
  color: var(--stats-text);
  margin-bottom: 8px;
}

.result-task__stats {
  color: var(--stats-subtle);
  margin-bottom: 10px;
}

.result-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}

.result-thumb {
  aspect-ratio: 1;
}

@media (max-width: 1080px) {
  .generate-grid {
    grid-template-columns: 1fr;
  }

  .generate-queue-slot {
    position: static;
  }

  .generate-queue-panel {
    position: static;
    inset: auto;
    height: auto;
    max-height: 540px;
  }

  .result-empty {
    padding: 48px 16px;
  }
}

@media (max-width: 720px) {
  .params-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .params-grid__model {
    grid-column: 1 / -1;
  }

  .tags-grid {
    grid-template-columns: 1fr;
  }
}

.custom-resolution-row {
  display: flex;
  gap: 10px;
  margin-top: 8px;
  flex-wrap: wrap;
}

.custom-resolution-row > * {
  flex: 1 1 120px;
}

.custom-resolution-hint {
  margin-top: 6px;
}

.custom-resolution-error {
  margin-top: 6px;
  font-size: 12px;
  color: rgb(var(--v-theme-error));
}

.reference-mode-row {
  max-width: 360px;
  margin-bottom: 12px;
}

.outfit-reference-section {
  margin-top: 16px;
}
</style>
