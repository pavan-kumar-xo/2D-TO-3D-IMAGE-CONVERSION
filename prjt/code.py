# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

#%% 1. Import Libraries
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
import torch
import open3d as o3d
from transformers import GLPNImageProcessor, GLPNForDepthEstimation

#%% 2. Load the model and processor
feature_extractor = GLPNImageProcessor.from_pretrained("vinvino02/glpn-nyu")
model = GLPNForDepthEstimation.from_pretrained("vinvino02/glpn-nyu")

#%% 3. Load and resize the image
image = Image.open("C:\\Users\\PAVAN\\.spyder-py3\\prjt\\DATA\\my_desk.jpg")


# Resize while keeping dimensions divisible by 32
new_height = 480 if image.height > 480 else image.height
new_height = new_height - (new_height % 32)
new_width = int(new_height * image.width / image.height)
diff = new_width % 32
new_width = new_width - diff if diff < 16 else new_width + (32 - diff)

new_size = (new_width, new_height)
image = image.resize(new_size)

#%% 4. Prepare the image for the model
inputs = feature_extractor(images=image, return_tensors="pt")

#%% 5. Get the prediction from the model
with torch.no_grad():
    outputs = model(**inputs)
    predicted_depth = outputs.predicted_depth

#%% 6. Post-processing
pad = 16
output = predicted_depth.squeeze().cpu().numpy() * 1000.0
output = output[pad:-pad, pad:-pad]
image = image.crop((pad, pad, image.width - pad, image.height - pad))

# Visualize the prediction
fig, ax = plt.subplots(1, 2)
ax[0].imshow(image)
ax[0].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
ax[1].imshow(output, cmap='plasma')
ax[1].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
plt.tight_layout()
plt.show()

#%% 7. Prepare the depth image for Open3D
width, height = image.size
depth_image = (output * 255 / np.max(output)).astype('uint8')
image_np = np.array(image)

# Create RGBD image
depth_o3d = o3d.geometry.Image(depth_image)
image_o3d = o3d.geometry.Image(image_np)
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    image_o3d, depth_o3d, convert_rgb_to_intensity=False
)

#%% 8. Create camera intrinsic
camera_intrinsic = o3d.camera.PinholeCameraIntrinsic()
camera_intrinsic.set_intrinsics(width, height, 500, 500, width / 2, height / 2)

#%% 9. Create 3D Point Cloud
pcd_raw = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, camera_intrinsic)
o3d.visualization.draw_geometries([pcd_raw])

#%% 10. Post-process point cloud
cl, ind = pcd_raw.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
pcd = pcd_raw.select_by_index(ind)

pcd.estimate_normals()
pcd.orient_normals_to_align_with_direction()

o3d.visualization.draw_geometries([pcd])

#%% 11. Surface reconstruction (Poisson)
mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=10, n_threads=1
)

# Rotate mesh upright
rotation = mesh.get_rotation_matrix_from_xyz((np.pi, 0, 0))
mesh.rotate(rotation, center=(0, 0, 0))

# Visualize the mesh
o3d.visualization.draw_geometries([mesh], mesh_show_back_face=True)

#%% 12. Export mesh
o3d.io.write_triangle_mesh(
    r"C:\Users\PAVAN\.spyder-py3\prjt\RESULT\office.ply", mesh
)
print("✅ 3D mesh saved to C:/Users/PAVAN/.spyder-py3/prjt/RESULT/office.ply")

