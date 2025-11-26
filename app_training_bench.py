import gradio as gr
import torch
import numpy as np

# Monkey-patch numpy for Gradio compatibility (types removed in newer numpy)
if not hasattr(np, 'bool8'):
    np.bool8 = np.bool
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'obj2sctype'):
    np.obj2sctype = lambda obj: np.dtype(obj).type

import plotly.graph_objects as go
import os
import time

from src.manifold_engine.distillery.trainer import HologramTrainer
from src.alchemy.materials import MaterialLibrary

# Initialize Trainer (Singleton for the App)
trainer = HologramTrainer()

# --- Helper Functions ---

def load_mesh_handler(file, material_name):
    if file is None:
        return "Please upload a .3mf file.", None
    
    msg = trainer.load_mesh(file.name, material_name)
    
    # Generate preview plot (Simple AABB wireframe for now)
    fig = go.Figure()
    
    # Plot bounds
    if trainer.aabb:
        min_c = trainer.aabb.min_corner.cpu().numpy()
        max_c = trainer.aabb.max_corner.cpu().numpy()
        
        # Draw box
        bx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        by = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        bz = [min_c[2], min_c[2], min_c[2], min_c[2], min_c[2]]
        
        tx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        ty = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        tz = [max_c[2], max_c[2], max_c[2], max_c[2], max_c[2]]
        
        fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode='lines', line=dict(color='blue'), name='Bottom'))
        fig.add_trace(go.Scatter3d(x=tx, y=ty, z=tz, mode='lines', line=dict(color='blue'), name='Top'))
        
        # Verticals
        for i in range(4):
            fig.add_trace(go.Scatter3d(
                x=[bx[i], tx[i]], y=[by[i], ty[i]], z=[bz[i], tz[i]],
                mode='lines', line=dict(color='blue'), showlegend=False
            ))

        fig.update_layout(scene=dict(aspectmode='data'), title="Target Object Bounds")
    else:
        fig.update_layout(title="No Bounds Detected")
    
    return msg, fig

def start_training_handler(num_rays, epochs, lr, layers, hidden, oracle_mode):
    print(f"DEBUG: Training Handler Called with rays={num_rays}, epochs={epochs}, mode={oracle_mode}")
    trainer.lr = lr
    trainer.initialize_model(hidden_dim=int(hidden), layers=int(layers))
    
    # Step 1: Generate Data
    print("DEBUG: Generating Dataset...")
    msg1 = trainer.generate_dataset(int(num_rays), mode=oracle_mode)
    print(f"DEBUG: Dataset Generation Result: {msg1}")
    
    if "Error" in msg1 or "Warning" in msg1:
        yield msg1, None, None
        return
        
    yield msg1, None, None
    
    # Step 2: Training Loop
    print("DEBUG: Starting Training Loop...")
    fig = go.Figure()
    fig.update_layout(title="Loss Curve", xaxis_title="Epoch", yaxis_title="Loss")
    
    loss_history = []
    
    for epoch in range(int(epochs)):
        loss = trainer.train_epoch()
        loss_history.append(loss)
        
        if epoch % 5 == 0 or epoch == int(epochs) - 1:
            fig.data = []
            fig.add_trace(go.Scatter(y=loss_history, mode='lines', name='Loss'))
            yield f"Epoch {epoch+1}/{epochs} - Loss: {loss:.6f}", fig, None
            
    msg_final = f"Training Complete. Final Loss: {loss_history[-1]:.6f}"
    yield msg_final, fig, "Model Ready for Testing"

def test_inference_handler(x, y, angle_x, angle_y):
    res = trainer.test_inference(x, y, angle_x, angle_y)
    if res is None:
        return None
        
    fig = go.Figure()
    
    # Plot Incident Ray
    p_in = res['in_pos'][0]
    d_in = res['in_dir'][0]
    
    length = 0.1
    start = p_in - d_in * length
    end = p_in
    
    fig.add_trace(go.Scatter3d(
        x=[start[0], end[0]], 
        y=[start[1], end[1]], 
        z=[start[2], end[2]], 
        mode='lines+markers', 
        line=dict(color='green', width=5),
        name='Incident Ray'
    ))
    
    # Plot Outgoing Ray
    if trainer.aabb:
        z_back = trainer.aabb.max_corner[2].item()
        p_out = np.array([res['out_pos'][0][0], res['out_pos'][0][1], z_back])
    else:
        p_out = res['out_pos'][0]
        
    d_out = res['out_dir'][0]
    end_out = p_out + d_out * length
    
    fig.add_trace(go.Scatter3d(
        x=[p_out[0], end_out[0]], 
        y=[p_out[1], end_out[1]], 
        z=[p_out[2], end_out[2]], 
        mode='lines+markers', 
        line=dict(color='red', width=5),
        name='Holographic Ray'
    ))
    
    # Add bounds context
    if trainer.aabb:
        min_c = trainer.aabb.min_corner.cpu().numpy()
        max_c = trainer.aabb.max_corner.cpu().numpy()
        
        bx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        by = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        bz = [min_c[2], min_c[2], min_c[2], min_c[2], min_c[2]]
        
        tx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        ty = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        tz = [max_c[2], max_c[2], max_c[2], max_c[2], max_c[2]]
        
        fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode='lines', line=dict(color='gray', width=2), showlegend=False))
        fig.add_trace(go.Scatter3d(x=tx, y=ty, z=tz, mode='lines', line=dict(color='gray', width=2), showlegend=False))
        for i in range(4):
            fig.add_trace(go.Scatter3d(x=[bx[i], tx[i]], y=[by[i], ty[i]], z=[bz[i], tz[i]], mode='lines', line=dict(color='gray', width=2), showlegend=False))

    fig.update_layout(scene=dict(aspectmode='data'), title="Ray Test")
    return fig

def debug_oracle_handler(x, y, angle_x, angle_y):
    path, msg = trainer.debug_trace_ray(x, y, angle_x, angle_y)
    if path is None:
        return None, msg
        
    fig = go.Figure()
    
    path = np.array(path)
    fig.add_trace(go.Scatter3d(
        x=path[:,0], y=path[:,1], z=path[:,2],
        mode='lines+markers',
        line=dict(color='orange', width=5),
        marker=dict(size=4),
        name='Oracle Path'
    ))
    
    # Draw Bounds
    if trainer.aabb:
        min_c = trainer.aabb.min_corner.cpu().numpy()
        max_c = trainer.aabb.max_corner.cpu().numpy()
        
        bx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        by = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        bz = [min_c[2], min_c[2], min_c[2], min_c[2], min_c[2]]
        tx = [min_c[0], max_c[0], max_c[0], min_c[0], min_c[0]]
        ty = [min_c[1], min_c[1], max_c[1], max_c[1], min_c[1]]
        tz = [max_c[2], max_c[2], max_c[2], max_c[2], max_c[2]]
        
        fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode='lines', line=dict(color='blue'), showlegend=False))
        fig.add_trace(go.Scatter3d(x=tx, y=ty, z=tz, mode='lines', line=dict(color='blue'), showlegend=False))
        for i in range(4):
            fig.add_trace(go.Scatter3d(x=[bx[i], tx[i]], y=[by[i], ty[i]], z=[bz[i], tz[i]], mode='lines', line=dict(color='blue'), showlegend=False))

    fig.update_layout(scene=dict(aspectmode='data'), title=f"Oracle Trace: {msg}")
    return fig, msg

def render_oracle_handler(res):
    img, msg = trainer.render_oracle_view(int(res), int(res))
    if img is None:
        return None, msg
        
    # Normalize depth map for display
    valid_mask = ~np.isnan(img)
    if np.any(valid_mask):
        min_d = np.nanmin(img)
        max_d = np.nanmax(img)
        
        if max_d > min_d:
            # Invert depth so closer = brighter? Or standard depth map.
            # Usually standard: black = close, white = far.
            img_norm = (img - min_d) / (max_d - min_d)
        else:
            img_norm = np.zeros_like(img)
            img_norm[valid_mask] = 0.5
    else:
        img_norm = np.zeros_like(img)
        
    # Convert to heatmap using matplotlib colormap? 
    # Gradio Image accepts numpy array.
    # Let's return grayscale for now.
    return img_norm, msg

def save_model_handler(filename):
    return trainer.save_model(filename)

# --- UI Layout ---

with gr.Blocks(title="HEGRI Holographic Factory", theme=gr.themes.Monochrome()) as app:
    gr.Markdown("# HEGRI Holographic Factory")
    gr.Markdown("Transform raw geometry into Neural Light Fields via Physical Oracles.")
    
    with gr.Tab("1. Setup & Ingestion"):
        with gr.Row():
            with gr.Column():
                file_input = gr.File(label="Upload 3MF Mesh", file_types=[".3mf"])
                material_dropdown = gr.Dropdown(choices=MaterialLibrary.list_presets(), value="N-BK7", label="Assign Material")
                
                with gr.Row():
                    load_btn = gr.Button("Load & Transmute", variant="primary")
                    # Debug button for easy testing
                    debug_load_btn = gr.Button("🦈 Load Shark (Debug)", variant="secondary")
                    
                status_load = gr.Textbox(label="Status")
            
            with gr.Column():
                preview_3d = gr.Plot(label="Object Preview")
        
        load_btn.click(load_mesh_handler, inputs=[file_input, material_dropdown], outputs=[status_load, preview_3d])
        
        # Debug handler
        def debug_shark_loader():
            class MockFile:
                name = "shark.3mf"
            return load_mesh_handler(MockFile(), "N-BK7")
            
        debug_load_btn.click(debug_shark_loader, inputs=[], outputs=[status_load, preview_3d])

        # Debug handler for Compound Object
        def debug_compound_loader():
            from src.primitives.composite import CompositePrimitive
            from src.primitives.analytic_3d import AnalyticSphere3D
            from src.manifold_engine.core.data_structures import AABB
            import logging
            logger = logging.getLogger(__name__)
            
            logger.info("Creating Debug Compound Object (Snowman)...")
            print("DEBUG: Loading Snowman...")
            
            # Two spheres stacked on Z axis
            s1 = AnalyticSphere3D(center=[0,0,-0.05], radius=0.05, ior=1.5, material_id=1, device=trainer.device)
            s2 = AnalyticSphere3D(center=[0,0,0.04], radius=0.03, ior=1.5, material_id=1, device=trainer.device)
            
            comp = CompositePrimitive([s1, s2])
            trainer.teacher_object = comp
            
            # Manual bounds setting
            b1 = s1.get_spatial_bound()
            b2 = s2.get_spatial_bound()
            
            min_c = torch.min(b1.min_corner, b2.min_corner)
            max_c = torch.max(b1.max_corner, b2.max_corner)
            trainer.aabb = AABB(min_c, max_c)
            
            # Bounds info for UI
            min_cn = trainer.aabb.min_corner.cpu().numpy()
            max_cn = trainer.aabb.max_corner.cpu().numpy()
            dims = max_cn - min_cn
            
            return f"Loaded Debug Compound (Snowman)\nBounds: {dims[0]:.3f}x{dims[1]:.3f}x{dims[2]:.3f}m", None
            
        debug_compound_btn = gr.Button("⛄ Load Compound (Debug)", variant="secondary")
        debug_compound_btn.click(debug_compound_loader, inputs=[], outputs=[status_load, preview_3d])

    with gr.Tab("2. Oracle Diagnostics (Debug)"):
        gr.Markdown("Directly query the physics engine to verify geometry and material properties. (Training data generation only)")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Single Wave Query")
                d_x = gr.Slider(minimum=-0.05, maximum=0.05, step=0.001, value=0, label="Pos X (m)")
                d_y = gr.Slider(minimum=-0.05, maximum=0.05, step=0.001, value=0, label="Pos Y (m)")
                d_ax = gr.Slider(minimum=-45, maximum=45, step=1, value=0, label="Angle X (deg)")
                d_ay = gr.Slider(minimum=-45, maximum=45, step=1, value=0, label="Angle Y (deg)")
                debug_btn = gr.Button("Query Oracle", variant="secondary")
                debug_log = gr.Textbox(label="Query Log")
                
                gr.Markdown("---")
                gr.Markdown("### Sensor View (Grid)")
                res_input = gr.Number(value=128, label="Resolution (WxH)", precision=0)
                render_btn = gr.Button("Render Sensor View", variant="secondary")
                render_status = gr.Textbox(label="Render Status")
            
            with gr.Column():
                debug_plot = gr.Plot(label="Wave Path Visualization")
                sensor_plot = gr.Image(label="Sensor Depth Map")
                
        debug_btn.click(debug_oracle_handler, inputs=[d_x, d_y, d_ax, d_ay], outputs=[debug_plot, debug_log])
        render_btn.click(render_oracle_handler, inputs=[res_input], outputs=[sensor_plot, render_status])

    with gr.Tab("3. Distillation Training"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Configuration")
                oracle_mode = gr.Dropdown(choices=["Ray Oracle", "Wave Oracle (WDF)"], value="Ray Oracle", label="Oracle Mode")
                num_rays = gr.Number(value=100000, label="Training Rays")
                epochs = gr.Number(value=100, label="Epochs")
                lr = gr.Number(value=1e-4, label="Learning Rate")
                
                gr.Markdown("### Network Architecture")
                layers = gr.Slider(minimum=2, maximum=10, value=5, step=1, label="SIREN Layers")
                hidden = gr.Slider(minimum=64, maximum=1024, value=256, step=64, label="Hidden Units")
                
                train_btn = gr.Button("Start Distillation", variant="primary")
            
            with gr.Column():
                loss_plot = gr.Plot(label="Training Progress")
                status_train = gr.Textbox(label="Log")
                
        train_btn.click(start_training_handler, 
                       inputs=[num_rays, epochs, lr, layers, hidden, oracle_mode], 
                       outputs=[status_train, loss_plot, status_train])

    with gr.Tab("4. Verification Lab"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Virtual Laser Pointer (Neural)")
                slider_x = gr.Slider(minimum=-0.05, maximum=0.05, step=0.001, value=0, label="Pos X (m)")
                slider_y = gr.Slider(minimum=-0.05, maximum=0.05, step=0.001, value=0, label="Pos Y (m)")
                slider_ax = gr.Slider(minimum=-30, maximum=30, step=1, value=0, label="Angle X (deg)")
                slider_ay = gr.Slider(minimum=-30, maximum=30, step=1, value=0, label="Angle Y (deg)")
                test_btn = gr.Button("Fire Holographic Ray")
                
                save_name = gr.Textbox(value="my_hologram.pth", label="Filename")
                save_btn = gr.Button("Export Model")
                save_status = gr.Textbox(label="Export Status")
                
            with gr.Column():
                ray_plot = gr.Plot(label="Inference Visualization")
        
        test_btn.click(test_inference_handler, 
                      inputs=[slider_x, slider_y, slider_ax, slider_ay], 
                      outputs=[ray_plot])
        
        save_btn.click(save_model_handler, inputs=[save_name], outputs=[save_status])

if __name__ == "__main__":
    app.queue().launch()
