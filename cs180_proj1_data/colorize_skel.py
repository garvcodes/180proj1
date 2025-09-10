# CS180 (CS280A): Project 1 starter Python code

# these are just some suggested libraries
# instead of scikit-image you could use matplotlib and opencv to read, write, and display images

import sys
import numpy as np
import skimage as sk
import skimage.io as skio
import matplotlib.pyplot as plt
import os


imname = sys.argv[1]

base = os.path.splitext(os.path.basename(imname))[0]  # e.g. "cathedral"
outdir = os.path.join("alignment_results", base)
os.makedirs(outdir, exist_ok=True)

# read in the image
im = skio.imread(imname)

# convert to double (might want to do this later on to save memory)    
im = sk.img_as_float(im)

print(im.shape)
print(im.shape[0])
    
# compute the height of each part (just 1/3 of total)
height = im.shape[0] // 3

print(height)

# separate color channels
b = im[:height]
g = im[height: 2*height]
r = im[2*height: 3*height]


### ITERATIVE ALIGNMENT SECTION STARTS HERE ###


#l2 norm takes the distance between two matrices, so a lower value is better
def l2_norm(layer1, layer2):
    difference = np.sqrt(np.sum((layer1 - layer2) ** 2))
    return difference

#Noramlized cross correlation is a dot product of the noramlized matrices, so a higher value is better
def ncc(layer1, layer2):
    layer1 = layer1 - np.mean(layer1)
    layer2 = layer2 - np.mean(layer2)

    layer1 = layer1.flatten() / np.linalg.norm(layer1)
    layer2 = layer2.flatten() / np.linalg.norm(layer2)

    score = np.dot(layer1, layer2)

    return score


#This function iteratively aligns the red and green layers to the blue
#The current iterative alignment is overcomplicated so that I can use it for the pyramid tecnique
#Below, I've incldued the basic, easily understandable code
'''

def iteratively_align_to_b(r, g, b, step_size, alignment_fxn):

    best_g_dx = 0
    best_g_dy = 0
    best_g_score = float('inf') if alignment_fxn == l2_norm else float('-inf')

    for x in range(g.shape[1]//step_size):
        for y in range(g.shape[0]//step_size):
            shifted_g = np.roll(np.roll(g, step_size*y, axis=0), step_size*x, axis=1)
            if alignment_fxn == l2_norm:
                if l2_norm(shifted_g, b) < best_g_score:
                    best_g_score = alignment_fxn(shifted_g, b)
                    best_g_dx = step_size*x
                    best_g_dy = step_size*y
            if alignment_fxn == ncc:
                if ncc(shifted_g, b) > best_g_score:
                    best_g_score = alignment_fxn(shifted_g, b)
                    best_g_dx = step_size*x
                    best_g_dy = step_size*y




    best_r_dx = dx_init
    best_r_dy = dy_init
    best_r_score = float('inf') if alignment_fxn == l2_norm else float('-inf')
    for x in range(r.shape[1]//step_size):
        for y in range(r.shape[0]//step_size):
            shifted_r = np.roll(np.roll(r, step_size*y, axis=0), step_size*x, axis=1)
            if alignment_fxn == l2_norm:
                if l2_norm(shifted_r, b) < best_r_score:
                    best_r_score = alignment_fxn(shifted_r, b)
                    best_r_dx = step_size*x
                    best_r_dy = step_size*y
            if alignment_fxn == ncc:
                if ncc(shifted_r, b) > best_r_score:
                    best_r_score = alignment_fxn(shifted_r, b)
                    best_r_dx = step_size*x
                    best_r_dy = step_size*y

    best_g = np.roll(np.roll(g, best_g_dy, axis=0), best_g_dx, axis=1)
    best_r = np.roll(np.roll(r, best_r_dy, axis=0), best_r_dx, axis=1)

    im_out = np.dstack([best_r, best_g, b])
    best_red_shifts = (best_r_dx, best_r_dy)
    best_green_shifts = (best_g_dx, best_g_dy)

    return im_out, best_red_shifts, best_green_shifts

'''

# Really, the only edits that I had to make to the above to make it feasible was to 
# add an initial dx, dy, and a search radius to comb through
# The initial dx, dy is used to get an initial guess from the prev pyramid layers
# The serach radius is used as the neigborhood to iterate through since we assumed before that we always started shifts at (0, 0)

# Pyramid alignment goes from course to fine, so instead of trying to align two huge images
# directly and iteratively, we blur the images and shrink them.

# At the bottom level, we can iteratively search pretty cheaply.
# We can multiply the found shift by 2 and then refine the alignment in a 
# smaller neigborhood then we would in a full iterative search

# We keep doing this until we get to full resolution

def iteratively_align_to_b(r, g, b, step_size, alignment_fxn, dx_init_r = 0, dy_init_r = 0, dx_init_g = 0, dy_init_g = 0, search_radius=None):
    
    if search_radius is None:
        search_radius = max(r.shape) // 15


    best_g_dx = dx_init_g
    best_g_dy = dy_init_g

    best_g_score = float('inf') if alignment_fxn == l2_norm else float('-inf')


    for x in range(dx_init_g - search_radius, dx_init_g + search_radius + 1, step_size):

        for y in range(dy_init_g - search_radius, dy_init_g + search_radius + 1, step_size):

            shifted_g = np.roll(np.roll(g, y, axis=0), x, axis=1)
            if alignment_fxn == l2_norm:
                if l2_norm(shifted_g, b) < best_g_score:
                    best_g_score = alignment_fxn(shifted_g, b)
                    best_g_dx = x
                    best_g_dy = y
            if alignment_fxn == ncc:
                if ncc(shifted_g, b) > best_g_score:
                    best_g_score = alignment_fxn(shifted_g, b)
                    best_g_dx = x
                    best_g_dy = y


    best_r_dx = dx_init_r
    best_r_dy = dy_init_r
    best_r_score = float('inf') if alignment_fxn == l2_norm else float('-inf')
    for x in range(dx_init_r - search_radius, dx_init_r + search_radius + 1, step_size):
        for y in range(dy_init_r - search_radius, dy_init_r + search_radius + 1, step_size):
            shifted_r = np.roll(np.roll(r, y, axis=0), x, axis=1)
            if alignment_fxn == l2_norm:
                if l2_norm(shifted_r, b) < best_r_score:
                    best_r_score = alignment_fxn(shifted_r, b)
                    best_r_dx = x
                    best_r_dy = y
            if alignment_fxn == ncc:
                if ncc(shifted_r, b) > best_r_score:
                    best_r_score = alignment_fxn(shifted_r, b)
                    best_r_dx = x
                    best_r_dy = y

    best_g = np.roll(np.roll(g, best_g_dy, axis=0), best_g_dx, axis=1)
    best_r = np.roll(np.roll(r, best_r_dy, axis=0), best_r_dx, axis=1)

    im_out = np.dstack([best_r, best_g, b])
    best_red_shifts = (best_r_dx, best_r_dy)
    best_green_shifts = (best_g_dx, best_g_dy)

    return im_out, best_red_shifts, best_green_shifts

### ITERATIVE ALIGNMENT SECTION ENDS HERE ###



### IMAGE PYRAMID SECTION STARTS HERE ###



# This convoluter takes the guassian blur over an image to be used for
# the pyramid alignmnent
def pyramid_convoluter(image):

    # Gaussian kernel
    K_gauss = (1/16) * np.array([[1,2,1],
                                [2,4,2],
                                [1,2,1]])

    I = np.eye(3)

    print("Gaussian blur convolution:", np.sum(I*K_gauss))

    ksize = K_gauss.shape[0]
    pad = ksize // 2
    
    padded = np.pad(image, pad, mode='constant')
    
    out = np.zeros_like(image, dtype=float)
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded[i:i+ksize, j:j+ksize]
            out[i, j] = np.sum(region * K_gauss)
    
    return out


# Takes every second element
def downsample(image):
    return image[::2, ::2]

#This basically creates multiple versions of the image at different resolutions
def pyramid_level_creator(image, levels):
    pyramid = [image]  
    
    current = image
    for i in range(1, levels):
        blurred = pyramid_convoluter(current)
        reduced = downsample(blurred)
        pyramid.append(reduced)
        current = reduced
    
    return pyramid

### IMAGE PYRAMID FUNCTIONS ENDS HERE ###

def pyramid_align_to_b(r, g, b, levels, alignment_fxn, step_size=1, pyramid_search_radius = 5):
    pyr_r = pyramid_level_creator(r, levels)
    pyr_g = pyramid_level_creator(g, levels)
    pyr_b = pyramid_level_creator(b, levels)

    shift_r = (0, 0)
    shift_g = (0, 0)


    for lvl in reversed(range(levels)):
        scale = 2 ** lvl
        r_lvl, g_lvl, b_lvl = pyr_r[lvl], pyr_g[lvl], pyr_b[lvl]

        # refine shifts at this level
        unused_image, shift_r, shift_g = iteratively_align_to_b(
            r_lvl, g_lvl, b_lvl,
            step_size=step_size,
            alignment_fxn=alignment_fxn,
            dx_init_g=shift_g[0]*2, 
            dy_init_g=shift_g[1]*2,
            dx_init_r=shift_r[0]*2,
            dy_init_r=shift_r[1]*2,
            search_radius=10  
        )

    # final aligned image at full resolution
    final_img, shift_r, shift_g = iteratively_align_to_b(r, g, b,
                                             step_size=step_size,
                                             alignment_fxn=alignment_fxn,
                                             dx_init_g=shift_g[0],
                                             dy_init_g=shift_g[1],
                                             dx_init_r=shift_r[0],
                                             dy_init_r=shift_r[1],
                                             search_radius=pyramid_search_radius)
    return final_img, shift_r, shift_g



### IMAGE PYRAMID IMPLEMENTATION ENDS HERE ###




### CROPPING STARTS HERE ###

def crop_to_overlap(r, g, b, shifts_r, shifts_g):
    r_dx, r_dy = shifts_r
    g_dx, g_dy = shifts_g

    # find how much we need to trim on each side
    left   = max(r_dx, g_dx, 0)
    right  = max(-r_dx, -g_dx, 0)
    top    = max(r_dy, g_dy, 0)
    bottom = max(-r_dy, -g_dy, 0)

    # crop all channels to the overlap region
    r_cropped = r[top:r.shape[0]-bottom, left:r.shape[1]-right]
    g_cropped = g[top:g.shape[0]-bottom, left:g.shape[1]-right]
    b_cropped = b[top:b.shape[0]-bottom, left:b.shape[1]-right]

    return r_cropped, g_cropped, b_cropped


def basic_crop(img, border=20):
    """Crop a fixed border off all sides of the image."""
    return img[border:-border, border:-border, :]



### CROPPING ENDS HERE ###




# Align and get shifts
im_out, red_shifts, green_shifts = pyramid_align_to_b(
    r, g, b, levels = 3,
    step_size=1,
    alignment_fxn=ncc,
    pyramid_search_radius=15
)

# Apply the shifts manually (np.roll)
r_aligned = np.roll(np.roll(r, red_shifts[1], axis=0), red_shifts[0], axis=1)
g_aligned = np.roll(np.roll(g, green_shifts[1], axis=0), green_shifts[0], axis=1)

#Save before cropping:
im_uncropped = np.dstack([r_aligned, g_aligned, b])
uncropped_uint8 = np.clip(im_uncropped, 0, 1) * 255
uncropped_uint8 = uncropped_uint8.astype(np.uint8)
skio.imsave(os.path.join(outdir, f"{base}_uncropped.jpg"), uncropped_uint8)

# Crop to overlap region
r_cropped, g_cropped, b_cropped = crop_to_overlap(r_aligned, g_aligned, b, red_shifts, green_shifts)

# Stack into RGB
im_out = np.dstack([r_cropped, g_cropped, b_cropped])


#Basic, dumb cropping here
im_out = basic_crop(im_out, border=20)   

# Convert to uint8 and save
im_out_uint8 = np.clip(im_out, 0, 1) * 255 
im_out_uint8 = im_out_uint8.astype(np.uint8)

print("BEST RED SHIFTS: " + str(red_shifts))
print("BEST GREEN SHIFTS: " + str(green_shifts))

skio.imsave(os.path.join(outdir, f"{base}_cropped.jpg"), im_out_uint8)

with open(os.path.join(outdir, "shifts.txt"), "w") as f:
    f.write(f"Best Red Shifts: {red_shifts}\n")
    f.write(f"Best Green Shifts: {green_shifts}\n")




### GETTING TO ADVANCED STUFF IF I HAVE TIME ONLY!!! ###

### END OF ADVANCED STUFF SECTION ###

skio.imshow(im_out)
skio.show()
