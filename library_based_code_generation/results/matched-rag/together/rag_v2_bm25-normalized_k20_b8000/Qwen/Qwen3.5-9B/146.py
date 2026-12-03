import os
from kubernetes import client, config
from kubernetes.client.rest import ApiException

def create_deployment(name: str, image: str, port: int, namespace: str = "default"):
    try:
        v1 = client.CoreV1Api()
        apps_v1 = client.AppsV1Api()
        
        container = client.V1Container(
            name=name,
            image=image,
            ports=[client.V1ContainerPort(container_port=port)]
        )
        
        deployment_spec = client.V1DeploymentSpec(
            replicas=1,
            selector=client.V1LabelSelector(match_labels={name: name}),
            template=client.V1PodSpec(containers=[container])
        )
        
        deployment = client.V1Deployment(
            api_version="apps/v1",
            kind="Deployment",
            metadata=client.V1ObjectMeta(name=name, namespace=namespace),
            spec=deployment_spec
        )
        
        apps_v1.create_namespaced_deployment(namespace=namespace, body=deployment)
        print(f"Deployment '{name}' created successfully.")
        return True
    except ApiException as e:
        print(f"Failed to create deployment: {e}")
        return False

def create_service(name: str, port: int, target_port: int, namespace: str = "default"):
    try:
        v1 = client.CoreV1Api()
        
        service_spec = client.V1ServiceSpec(
            selector={name: name},
            ports=[client.V1ServicePort(port=port, target_port=target_port)]
        )
        
        service = client.V1Service(
            api_version="v1",
            kind="Service",
            metadata=client.V1ObjectMeta(name=name, namespace=network),
            spec=service_spec
        )
        
        v1.create_namespaced_service(namespace=namespace, body=service)
        print(f"Service '{name}' created successfully.")
        return True
    except ApiException as e:
        print(f"Failed to create service: {e}")
        return False

def create_ingress(name: str, host: str, path: str, service_name: str, service_port: int, namespace: str = "default"):
    try:
        v1 = client.CoreV1Api()
        
        ingress_spec = client.V1IngressSpec(
            rules=[client.V1IngressRule(
                host=host,
                http=client.V1HTTPIngressRuleValue(
                    paths=[client.V1HTTPIngressPath(path=path, backend=client.V1IngressBackend(
                        service=client.V1IngressServiceBackend(name=service_name, port=client.V1ServiceBackendPort(number=service_port)))
                    ))
                )
            )]
        )
        
        ingress = client.V1Ingress(
            api_version="networking.k8s.io/v1",
            kind="Ingress",
            metadata=client.V1ObjectMeta(name=name, namespace=namespace),
            spec=ingress_spec
        )
        
        v1.create_namespaced_ingress(namespace=namespace, body=ingress)
        print(f"Ingress '{name}' created successfully.")
        return True
    except ApiException as e:
        print(f"Failed to create ingress: {e}")
        return False

def main():
    try:
        config.load_kube_config()
        v1 = client.CoreV1Api()
        
        app_name = "my-app"
        image = "nginx:latest"
        container_port = 80
        service_port = 80
        host = "my-app.example.com"
        path = "/"
        namespace = "default"
        
        if not create_deployment(app_name, image, container_port, namespace):
            return
        
        if not create_service(app_name, service_port, container_port, namespace):
            return
        
        if not create_ingress(app_name, host, path, app_name, service_port, namespace):
            return
            
        print("All resources created successfully.")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()