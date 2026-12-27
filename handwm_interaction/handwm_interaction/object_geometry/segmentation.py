"""Object mask of one frame: Grounding DINO box -> SAM 2 mask, or dataset labels.

Writes target_mask.png, background_mask.png (pixels usable for the table fit),
cutout.png (RGBA crop for mesh generation), mask_preview.jpg and
segmentation.json. Later stages read only these files.
"""
import numpy as np
from PIL import Image

from handwm_interaction.data.ycb import DETECTION_PROMPTS, YCB_NAMES
from handwm_interaction.io_utils import save_mask, write_json

DINO = 'IDEA-Research/grounding-dino-base'
SAM = 'facebook/sam2.1-hiera-large'


class Segmenter:
    """Detects every object of the scene by name, segments each box with SAM 2."""

    def __init__(self):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection, Sam2Model, Sam2Processor
        self.dino_processor = AutoProcessor.from_pretrained(DINO)
        self.dino = GroundingDinoForObjectDetection.from_pretrained(DINO).eval().to('cuda')
        self.sam_processor = Sam2Processor.from_pretrained(SAM)
        self.sam = Sam2Model.from_pretrained(SAM).eval().to('cuda')
        self.inference_mode = torch.inference_mode

    def segment(self, image, labels, target, depth, target_prompt=None, target_rank=1):
        """Returns (candidates, (index, mask) of the target or None, union of the
        usable masks of all scene objects)."""
        candidates = []
        width, height = image.size
        with self.inference_mode():
            for label in labels:
                prompt = ((target_prompt or DETECTION_PROMPTS[label]) if label == target
                          else DETECTION_PROMPTS[label]) + '.'
                inputs = self.dino_processor(images=image, text=prompt, return_tensors='pt').to('cuda')
                answers = self.dino_processor.post_process_grounded_object_detection(
                    self.dino(**inputs), inputs.input_ids, threshold=.20, text_threshold=.20,
                    target_sizes=[(height, width)])[0]
                for i in answers['scores'].argsort(descending=True)[:3].tolist():
                    box = answers['boxes'][i].cpu().numpy().clip([0, 0, 0, 0], [width, height, width, height])
                    if box[2] > box[0] and box[3] > box[1]:
                        candidates.append(dict(ycb_id=label, prompt=prompt, detection_score=float(answers['scores'][i]),
                                               box_xyxy=box.tolist()))
            if not candidates:
                return [], None, None
            inputs = self.sam_processor(images=image, input_boxes=[[x['box_xyxy'] for x in candidates]],
                                        return_tensors='pt').to('cuda')
            outputs = self.sam(**inputs, multimask_output=True)
            masks = self.sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs['original_sizes'])[0].numpy()
            quality = outputs.iou_scores[0].cpu().numpy()
        foreground = np.zeros((height, width), dtype=bool)
        selected = None
        eligible_targets = 0
        for i, candidate in enumerate(candidates):
            k = int(np.argmax(quality[i]))
            mask = masks[i, k].astype(bool)
            points = int(np.count_nonzero(mask & (depth > 100) & (depth < 3000)))  # mm
            area = int(mask.sum())
            usable = points >= 200 and area < mask.size * .25
            candidate.update(mask_score=float(quality[i, k]), mask_pixels=area,
                             valid_depth_pixels=points, usable=usable)
            if usable:
                foreground |= mask
                if candidate['ycb_id'] == target:
                    eligible_targets += 1
                    if eligible_targets == target_rank:
                        selected = i, mask
        return candidates, selected, foreground


def _save(dest, image, mask, background, margin=20):
    save_mask(dest/'target_mask.png', mask)
    save_mask(dest/'background_mask.png', background)
    rgba = np.dstack((np.asarray(image), mask.astype(np.uint8)*255))
    y, x = np.where(mask)
    Image.fromarray(rgba).crop((max(0, int(x.min())-margin), max(0, int(y.min())-margin),
                                min(image.width, int(x.max())+margin+1),
                                min(image.height, int(y.max())+margin+1))).save(dest/'cutout.png')
    overlay = np.asarray(image).copy()
    overlay[mask] = .65*overlay[mask] + .35*np.array([0, 255, 50])
    Image.fromarray(overlay).save(dest/'mask_preview.jpg')


def segment_frame(frames, frame, meta, dest, settings, segmenter=None):
    """frames: camera directory holding this frame. The target is the grasped object."""
    ycb = meta['ycb_ids'][meta['ycb_grasp_ind']]
    image = Image.open(frames/f'color_{frame:06d}.jpg').convert('RGB')
    record = dict(source=settings['source'], source_frame=frame, camera=frames.name, target_id=ycb,
                  object_name=YCB_NAMES[ycb])
    if settings['source'] == 'dexycb':
        with np.load(frames/f'labels_{frame:06d}.npz') as labels:
            seg = labels['seg']
        mask, background = seg == ycb, seg == 0
        if not mask.any():
            raise ValueError(f'{YCB_NAMES[ycb]} is not in the dataset labels of frame {frame}')
        write_json(dest/'segmentation.json', record)
    else:
        depth = np.asarray(Image.open(frames/f'aligned_depth_to_color_{frame:06d}.png'))
        prompt, rank = settings['target_prompt'], int(settings['target_rank'])
        candidates, selected, foreground = segmenter.segment(image, meta['ycb_ids'], ycb, depth, prompt, rank)
        write_json(dest/'segmentation.json', dict(
            record, models=[DINO, SAM], target_prompt_override=prompt, target_usable_rank=rank,
            selected_index=selected[0] if selected else None, candidates=candidates))
        if selected is None:
            raise ValueError(f'no Grounding DINO/SAM 2 mask with usable depth for {YCB_NAMES[ycb]}')
        mask, background = selected[1], ~foreground
    _save(dest, image, mask, background)
